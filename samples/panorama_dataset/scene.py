import fnmatch
import logging
from math import pi, radians

import bpy
from mathutils import Matrix, Vector


MODEL_SUFFIXES = {'.blend', '.glb', '.gltf', '.obj'}
TOOLBOX_PARTS = ('wall', 'ceil', 'floor', 'others')
logger = logging.getLogger(__name__)


class BlenderScene:
    def __init__(self, scene):
        self._scene = scene

    @staticmethod
    def discover(root, input_format):
        if input_format == 'models':
            paths = [root] if root.is_file() else sorted(root.rglob('*'))
            for path in paths:
                if path.is_file() and path.suffix.lower() in MODEL_SUFFIXES:
                    scene_id = path.relative_to(root).with_suffix('').as_posix() if root.is_dir() else path.stem
                    yield scene_id, [path]
            return
        if input_format != 'toolbox' or not root.is_dir():
            raise ValueError('toolbox input requires a directory of exported house/room folders')

        for house in sorted(path for path in root.iterdir() if path.is_dir()):
            for room in sorted(path for path in house.iterdir() if path.is_dir()):
                parts = [path for group in TOOLBOX_PARTS for path in sorted((room / group).glob('*.obj'))]
                merged = room / 'meshes.obj'
                if parts or merged.is_file():
                    furniture = [path for path in sorted(room.glob('*.obj')) if path != merged]
                    yield room.relative_to(root).as_posix(), (parts or [merged]) + furniture

    @classmethod
    def load(cls, sources):
        if sources[0].suffix.lower() == '.blend':
            bpy.ops.wm.open_mainfile(filepath=str(sources[0]), load_ui=False, use_scripts=False)
        else:
            bpy.ops.wm.read_factory_settings(use_empty=True)
            for path in sources:
                if path.suffix.lower() == '.obj':
                    bpy.ops.wm.obj_import(filepath=str(path), forward_axis='NEGATIVE_Z', up_axis='Y')
                else:
                    bpy.ops.import_scene.gltf(filepath=str(path))

        bpy.context.view_layer.update()
        return cls(bpy.context.scene)

    def model_bounds(self):
        corners = [
            obj.matrix_world @ Vector(corner)
            for obj in self._scene.objects
            if obj.type == 'MESH' and not obj.hide_render and len(obj.data.vertices)
            for corner in obj.bound_box
        ]
        if not corners:
            raise ValueError('Scene contains no renderable meshes')

        low = Vector([min(point[axis] for point in corners) for axis in range(3)])
        high = Vector([max(point[axis] for point in corners) for axis in range(3)])
        if min(high - low) <= 0:
            raise ValueError('Scene bounds must have positive extent on all axes')
        return low, high

    @staticmethod
    def _relative_point(bounds, xyz):
        low, high = bounds
        return Vector([a + (b - a) * f for a, b, f in zip(low, high, xyz)])

    def camera_center(self, bounds, settings):
        if 'position_world' in settings:
            return Vector(settings['position_world'])

        depsgraph = bpy.context.evaluated_depsgraph_get()
        height = bounds[1].z - bounds[0].z
        down = Vector((0, 0, -1))
        clearance_directions = [Vector(axis) for axis in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1))]
        search_directions = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
        x, y, z = settings['position_relative']

        offsets = [(0, 0)]
        for step in (0.08, 0.16, 0.24, 0.32):
            offsets.extend((dx * step, dy * step) for dx, dy in search_directions)

        for dx, dy in offsets:
            candidate_x = x + dx
            candidate_y = y + dy
            if not (0 < candidate_x < 1 and 0 < candidate_y < 1):
                continue

            center = self._relative_point(bounds, (candidate_x, candidate_y, z))
            hit, location, normal, *_ = self._scene.ray_cast(depsgraph, center, down, distance=height)
            if not hit or abs(normal.z) < 0.7 or location.z > bounds[0].z + 0.2 * height:
                continue

            clearance = height * 0.055
            if center.z - location.z < clearance:
                continue

            has_clearance = all(
                not self._scene.ray_cast(depsgraph, center, direction, distance=clearance)[0]
                for direction in clearance_directions
            )
            if has_clearance:
                return center

        raise ValueError('No free camera position found above the floor; set camera.position_world for this scene')

    @staticmethod
    def _pattern_coordinates(nodes, links, vector, rule):
        if rule.get('pattern_plane', 'xy') == 'xy' or rule.get('mapping') == 'uv':
            return vector
        if rule['pattern_plane'] != 'wall':
            raise ValueError('pattern_plane must be xy or wall')

        geometry = nodes.new('ShaderNodeNewGeometry')
        tangent = nodes.new('ShaderNodeVectorMath')
        tangent.operation = 'CROSS_PRODUCT'
        links.new(geometry.outputs['True Normal'], tangent.inputs[0])
        tangent.inputs[1].default_value = (0, 0, 1)

        horizontal = nodes.new('ShaderNodeVectorMath')
        horizontal.operation = 'DOT_PRODUCT'
        links.new(vector, horizontal.inputs[0])
        links.new(tangent.outputs['Vector'], horizontal.inputs[1])

        axes = nodes.new('ShaderNodeSeparateXYZ')
        links.new(vector, axes.inputs[0])

        plane = nodes.new('ShaderNodeCombineXYZ')
        links.new(horizontal.outputs['Value'], plane.inputs['X'])
        links.new(axes.outputs['Z'], plane.inputs['Y'])
        return plane.outputs['Vector']

    @staticmethod
    def _color_ramp(nodes, links, signal, low, high, stops=(0.0, 1.0)):
        ramp = nodes.new('ShaderNodeValToRGB')
        links.new(signal, ramp.inputs['Fac'])
        for element, position, color in zip(ramp.color_ramp.elements, stops, (low, high)):
            element.position = position
            element.color = color
        return ramp.outputs['Color']

    @staticmethod
    def _wave(nodes, links, vector, axis, distortion=0.0):
        wave = nodes.new('ShaderNodeTexWave')
        wave.bands_direction = axis
        wave.inputs['Scale'].default_value = 1.0
        wave.inputs['Distortion'].default_value = distortion
        links.new(vector, wave.inputs['Vector'])
        return wave.outputs['Fac']

    @staticmethod
    def _noise(nodes, links, vector, scale=1.0):
        noise = nodes.new('ShaderNodeTexNoise')
        noise.inputs['Scale'].default_value = scale
        links.new(vector, noise.inputs['Vector'])
        return noise

    @classmethod
    def _cell_motif(cls, nodes, links, vector, pattern, low, high):
        cells = nodes.new('ShaderNodeTexVoronoi')
        cells.voronoi_dimensions = '2D'
        cells.inputs['Scale'].default_value = 1.0
        cells.inputs['Randomness'].default_value = 0.0
        stops = (0.16, 0.22)

        if pattern == 'rosettes':
            cells.distance = 'MINKOWSKI'
            cells.inputs['Exponent'].default_value = 0.55
            stops = (0.33, 0.39)
        elif pattern == 'terrazzo':
            cells.distance = 'CHEBYCHEV'
            cells.inputs['Randomness'].default_value = 1.0
            stops = (0.22, 0.26)
        elif pattern == 'veins':
            cells.feature = 'DISTANCE_TO_EDGE'
            cells.inputs['Randomness'].default_value = 0.85
            stretch = nodes.new('ShaderNodeVectorMath')
            stretch.operation = 'MULTIPLY'
            stretch.inputs[1].default_value = (1.0, 0.55, 1.0)
            links.new(vector, stretch.inputs[0])
            vector = stretch.outputs['Vector']
            stops = (0.008, 0.045)

        if pattern in {'terrazzo', 'veins'}:
            noise = cls._noise(nodes, links, vector, scale=1.7)
            warp = nodes.new('ShaderNodeVectorMath')
            warp.operation = 'MULTIPLY_ADD'
            links.new(noise.outputs['Color'], warp.inputs[0])
            warp.inputs[1].default_value = (0.85, 0.85, 0.0)
            links.new(vector, warp.inputs[2])
            vector = warp.outputs['Vector']

        links.new(vector, cells.inputs['Vector'])
        if pattern == 'terrazzo':
            mask = cls._color_ramp(nodes, links, cells.outputs['Distance'], (1, 1, 1, 1), (0, 0, 0, 1), stops)

            chips = nodes.new('ShaderNodeMixRGB')
            chips.inputs[0].default_value = 0.35
            chips.inputs[1].default_value = high
            links.new(cells.outputs['Color'], chips.inputs[2])

            mix = nodes.new('ShaderNodeMixRGB')
            links.new(mask, mix.inputs[0])
            mix.inputs[1].default_value = low
            links.new(chips.outputs['Color'], mix.inputs[2])
            return mix.outputs['Color']

        return cls._color_ramp(nodes, links, cells.outputs['Distance'], high, low, stops)

    @classmethod
    def _jointed_color(cls, nodes, links, vector, pattern, rule, low, high):
        pattern_node = nodes.new('ShaderNodeTexBrick')
        is_timber = pattern == 'planks'
        staggered = pattern in {'planks', 'brick'}
        default_size = (0.72, 0.14) if is_timber else (0.43, 0.43)
        width, height = rule.get('cell_size', default_size)
        default_joint_color = (0.075, 0.046, 0.025) if is_timber else (0.28, 0.26, 0.23)
        joint_color = rule.get('joint_color', default_joint_color)
        pattern_node.offset = rule.get('row_offset', 0.52 if staggered else 0.0)
        pattern_node.offset_frequency = 2
        pattern_inputs = {
            'Scale': 1.0,
            'Brick Width': width,
            'Row Height': height,
            'Mortar Size': rule.get('joint_width', 0.0025 if is_timber else 0.006),
            'Mortar Smooth': 0.015,
            'Color1': low,
            'Color2': high,
            'Mortar': (*joint_color, 1),
        }
        for name, value in pattern_inputs.items():
            pattern_node.inputs[name].default_value = value
        links.new(vector, pattern_node.inputs['Vector'])

        grain = nodes.new('ShaderNodeVectorMath')
        grain.operation = 'MULTIPLY'
        grain.inputs[1].default_value = (1.8, 90.0, 3.0) if is_timber else (16.0, 16.0, 16.0)
        links.new(vector, grain.inputs[0])
        noise = cls._noise(nodes, links, grain.outputs['Vector'])

        mix = nodes.new('ShaderNodeMixRGB')
        mix.blend_type = 'MULTIPLY'
        mix.inputs[0].default_value = 0.32 if is_timber else 0.12
        links.new(pattern_node.outputs['Color'], mix.inputs[1])
        links.new(noise.outputs['Fac'], mix.inputs[2])
        return mix.outputs['Color']

    @classmethod
    def _procedural_color(cls, nodes, links, vector, rule):
        pattern = rule.get('pattern', 'noise')
        low = (*rule['color_low'], 1)
        if pattern == 'solid':
            color = nodes.new('ShaderNodeRGB')
            color.outputs[0].default_value = low
            return color.outputs[0]

        high = (*rule['color_high'], 1)
        vector = cls._pattern_coordinates(nodes, links, vector, rule)
        angle = rule.get('angle_deg', 45 if pattern == 'diamonds' else 0)
        if angle:
            rotate = nodes.new('ShaderNodeVectorRotate')
            rotate.rotation_type = 'Z_AXIS'
            rotate.inputs['Angle'].default_value = radians(angle)
            links.new(vector, rotate.inputs['Vector'])
            vector = rotate.outputs['Vector']

        if pattern in {'planks', 'tiles', 'diamonds', 'brick'}:
            return cls._jointed_color(nodes, links, vector, pattern, rule, low, high)

        if pattern in {'dots', 'rosettes', 'terrazzo', 'veins'}:
            return cls._cell_motif(nodes, links, vector, pattern, low, high)

        if pattern == 'checks':
            checker = nodes.new('ShaderNodeTexChecker')
            checker.inputs['Scale'].default_value = 1.0
            checker.inputs['Color1'].default_value = low
            checker.inputs['Color2'].default_value = high
            links.new(vector, checker.inputs['Vector'])
            return checker.outputs['Color']

        if pattern == 'weave':
            warp = cls._wave(nodes, links, vector, 'X')
            weft = cls._wave(nodes, links, vector, 'Y')
            threads = nodes.new('ShaderNodeMath')
            threads.operation = 'MULTIPLY'
            links.new(warp, threads.inputs[0])
            links.new(weft, threads.inputs[1])
            return cls._color_ramp(nodes, links, threads.outputs[0], low, high, (0.10, 0.56))

        if pattern in {'waves', 'stripes'}:
            distortion, stops = (1.3, (0.68, 0.83)) if pattern == 'waves' else (0.0, (0.46, 0.52))
            bands = cls._wave(nodes, links, vector, 'X', distortion)
            return cls._color_ramp(nodes, links, bands, low, high, stops)

        if pattern in {'noise', 'speckle'}:
            grain = cls._noise(nodes, links, vector)
            stops = (0.55, 0.64) if pattern == 'speckle' else (0.0, 1.0)
            return cls._color_ramp(nodes, links, grain.outputs['Fac'], low, high, stops)

        raise ValueError(f'Unsupported procedural material pattern: {pattern}')

    def override_material(self, bounds, rule):
        patterns = rule['objects']
        objects = [
            obj for obj in self._scene.objects
            if obj.type == 'MESH' and any(fnmatch.fnmatchcase(obj.name, pattern) for pattern in patterns)
        ]
        self._apply_material(bounds, rule, objects)

    def _apply_material(self, bounds, rule, objects):
        if not objects:
            logger.warning('Material rule %r matched no meshes', rule['objects'])
            return

        mapping = rule.get('mapping', 'box')
        if mapping not in {'uv', 'box'}:
            raise ValueError('Material mapping must be uv or box')
        if mapping == 'uv' and any(not obj.data.uv_layers for obj in objects):
            raise ValueError(f"Material rule {rule['objects']!r} requires meshes with UVs")

        material_name = rule.get('name', rule['objects'])
        material = bpy.data.materials.new(f'Dataset {material_name}')
        material.use_nodes = True
        nodes, links = material.node_tree.nodes, material.node_tree.links
        shader = next(node for node in nodes if node.type == 'BSDF_PRINCIPLED')
        shader.inputs['Roughness'].default_value = rule.get('roughness', 0.8)
        coord = nodes.new('ShaderNodeTexCoord')
        if mapping == 'box':
            origin = bpy.data.objects.new('Dataset texture coordinates', None)
            self._scene.collection.objects.link(origin)
            origin.location = bounds[0]
            origin.scale = (bounds[1].z - bounds[0].z,) * 3
            coord.object = origin

        scale = nodes.new('ShaderNodeVectorMath')
        scale.operation = 'SCALE'
        scale.inputs['Scale'].default_value = rule.get('repeat', 1.0)
        coordinates = 'Object' if mapping == 'box' else 'UV'
        links.new(coord.outputs[coordinates], scale.inputs[0])

        if 'image' in rule:
            tex = nodes.new('ShaderNodeTexImage')
            tex.image = bpy.data.images.load(rule['image'], check_existing=True)
            if mapping == 'box':
                tex.projection = 'BOX'
                tex.projection_blend = rule.get('box_blend', 0.15)
            links.new(scale.outputs['Vector'], tex.inputs['Vector'])
            color = tex.outputs['Color']
        else:
            color = self._procedural_color(nodes, links, scale.outputs['Vector'], rule)
        links.new(color, shader.inputs['Base Color'])

        relief = rule.get('relief', 0.0)
        if relief:
            height = color
            if 'grain_scale' in rule:
                noise = self._noise(nodes, links, coord.outputs[coordinates], scale=rule['grain_scale'])
                height = noise.outputs['Fac']

            bump = nodes.new('ShaderNodeBump')
            bump.inputs['Distance'].default_value = relief
            links.new(height, bump.inputs['Height'])
            links.new(bump.outputs['Normal'], shader.inputs['Normal'])

        for obj in objects:
            if obj.data.users > 1:
                obj.data = obj.data.copy()
            if obj.material_slots:
                for slot in obj.material_slots:
                    slot.material = material
            else:
                obj.data.materials.append(material)

        return material

    def room_surfaces(self, bounds):
        min_corner, max_corner = bounds
        width, length, height = max_corner - min_corner
        meshes = []
        for obj in self._scene.objects:
            if obj.type != 'MESH' or obj.hide_render or not obj.data.polygons:
                continue

            corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
            low = Vector([min(p[i] for p in corners) for i in range(3)])
            high = Vector([max(p[i] for p in corners) for i in range(3)])
            meshes.append((obj, low, high))

        slabs = [
            (obj, low, high) for obj, low, high in meshes
            if high.z - low.z < 0.08 * height
            and (high.x - low.x) * (high.y - low.y) >= 0.30 * width * length
        ]
        if len(slabs) < 2:
            return {}, bounds

        floor_z = min(high.z for _, _, high in slabs)
        ceiling_z = max(low.z for _, low, _ in slabs)
        room_height = ceiling_z - floor_z
        if room_height < 0.35 * height:
            return {}, bounds

        margin = 0.10 * room_height
        surfaces = {
            'floor': [obj for obj, _, high in slabs if abs(high.z - floor_z) <= margin],
            'ceiling': [obj for obj, low, _ in slabs if abs(low.z - ceiling_z) <= margin],
            'wall': [
                obj for obj, low, high in meshes
                if abs(low.z - floor_z) <= margin and abs(high.z - ceiling_z) <= margin
                and max((high.x - low.x) / width, (high.y - low.y) / length) >= 0.20
            ],
        }
        room_low, room_high = min_corner.copy(), max_corner.copy()
        room_low.z, room_high.z = floor_z, ceiling_z
        return surfaces, (room_low, room_high)

    @staticmethod
    def _has_image_texture(obj):
        for slot in obj.material_slots:
            material = slot.material
            if not material or not material.node_tree:
                continue

            for node in material.node_tree.nodes:
                if node.type != 'TEX_IMAGE' or not node.image:
                    continue
                if any(output.is_linked for output in node.outputs):
                    return True

        return False

    def apply_surface_materials(self, bounds, room_bounds, surfaces, materials):
        assigned = {}
        for surface, rule in materials.items():
            objects = surfaces.get(surface, [])
            if not objects:
                logger.warning('No %s meshes identified; use a material rule with explicit object names', surface)
                continue

            bare = [obj for obj in objects if not self._has_image_texture(obj)]
            if bare:
                object_names = [obj.name for obj in bare]
                material = self._apply_material(bounds, {**rule, 'objects': object_names}, bare)
                assigned[surface] = (material, bare)
                logger.info('%s: %s on %s', surface, rule.get('name', surface), ', '.join(object_names))

        if 'ceiling' in assigned and 'wall' in assigned:
            ceiling_material, _ = assigned['ceiling']
            _, walls = assigned['wall']
            floor, ceiling = (point.z for point in room_bounds)
            height = ceiling - floor
            lower_limit = ceiling - 0.15 * height
            upper_limit = ceiling + 0.06 * height

            for wall in walls:
                normal_matrix = wall.matrix_world.to_3x3().inverted_safe().transposed()
                faces = []
                for face in wall.data.polygons:
                    center_height = (wall.matrix_world @ face.center).z
                    if lower_limit <= center_height <= upper_limit:
                        normal = (normal_matrix @ face.normal).normalized()
                        if abs(normal.z) > 0.95:
                            faces.append(face)

                if faces:
                    ceiling_slot = len(wall.data.materials)
                    wall.data.materials.append(ceiling_material)
                    for face in faces:
                        face.material_index = ceiling_slot
                    logger.info('Ceiling: assigned %s horizontal faces of %s', len(faces), wall.name)

    def set_lighting(self, bounds, settings):
        for light in {obj.data for obj in self._scene.objects if obj.type == 'LIGHT'}:
            light.energy *= settings['imported_light_scale']

        self._scene.world = bpy.data.worlds.new('Dataset World')
        self._scene.world.use_nodes = True
        background = self._scene.world.node_tree.nodes.get('Background')
        background.inputs['Color'].default_value = (*settings['world_color'], 1.0)
        background.inputs['Strength'].default_value = settings['world_strength']

        height = bounds[1].z - bounds[0].z
        for index, recipe in enumerate(settings.get('area_lights', [])):
            light = bpy.data.lights.new(f"Dataset Area {index + 1}", 'AREA')
            light.energy = recipe['power'] * height ** 2
            light.color = recipe['color']
            light.size = recipe['size'] * height

            obj = bpy.data.objects.new(light.name, light)
            self._scene.collection.objects.link(obj)
            obj.location = self._relative_point(bounds, recipe['position'])
            direction = self._relative_point(bounds, recipe['target']) - obj.location
            if direction.length == 0:
                raise ValueError('Area light position and target must differ')
            obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

    def setup_render(self, settings, lighting, threads=None):
        self._scene.render.engine = 'CYCLES'
        self._scene.cycles.device = settings['device']
        self._scene.cycles.samples = settings['samples']
        self._scene.cycles.seed = settings['seed']
        self._scene.cycles.use_denoising = settings['denoise']

        self._scene.render.image_settings.file_format = 'PNG'
        self._scene.render.image_settings.color_mode = 'RGB'
        self._scene.render.image_settings.color_depth = '8'
        self._scene.render.resolution_percentage = 100
        self._scene.render.pixel_aspect_x = self._scene.render.pixel_aspect_y = 1
        self._scene.render.use_file_extension = True
        self._scene.render.use_border = False
        self._scene.render.use_multiview = False
        self._scene.render.use_compositing = False
        self._scene.render.use_sequencer = False
        self._scene.render.use_motion_blur = False
        self._scene.render.film_transparent = False
        self._scene.render.use_persistent_data = True

        for marker in self._scene.timeline_markers:
            marker.camera = None
        if threads is not None:
            self._scene.render.threads_mode = 'FIXED'
            self._scene.render.threads = threads

        self._scene.view_settings.view_transform = 'AgX'
        self._scene.view_settings.look = 'None'
        self._scene.view_settings.gamma = 1
        self._scene.view_settings.exposure = lighting['exposure']

    def make_cameras(self, bounds, center, settings):
        pinhole = bpy.data.cameras.new('Dataset Perspective')
        pinhole.type = 'PERSP'
        pinhole.sensor_fit = 'HORIZONTAL'
        pinhole.sensor_width = settings['sensor_width_mm']
        pinhole.lens = settings['focal_mm']
        extent = (bounds[1] - bounds[0]).length
        pinhole.clip_start = max(0.00001, extent * 0.0001)
        pinhole.clip_end = max(1.0, extent * 10)
        pano = pinhole.copy()
        pano.name = 'Dataset Panorama'
        pano.type = 'PANO'
        pano.panorama_type = 'EQUIRECTANGULAR'
        pano.longitude_min, pano.longitude_max = -pi, pi
        pano.latitude_min, pano.latitude_max = -pi / 2, pi / 2
        cameras = []
        for data in (pinhole, pano):
            camera = bpy.data.objects.new(data.name, data)
            self._scene.collection.objects.link(camera)
            camera.location = center
            camera.rotation_mode = 'QUATERNION'
            cameras.append(camera)
        return cameras

    @staticmethod
    def orient(camera, rotation):
        camera.rotation_quaternion = Matrix(rotation.tolist()).to_quaternion()

    def select_camera(self, camera, size):
        self._scene.camera = camera
        self._scene.render.resolution_x, self._scene.render.resolution_y = size

    def render_png(self, camera, size, path):
        self.select_camera(camera, size)
        self._scene.render.filepath = str(path)
        if bpy.ops.render.render(write_still=True) != {'FINISHED'} or not path.is_file():
            raise RuntimeError(f"Blender failed to save {path.name}")

    def save_preview(self, path, pinhole, data):
        if path.suffix.lower() != '.blend' or path.exists():
            raise ValueError('--preview requires a new .blend output path')

        path.parent.mkdir(parents=True, exist_ok=True)
        self._scene.frame_start = self._scene.frame_current
        for index, pose in enumerate(data['poses'], self._scene.frame_start):
            self.orient(pinhole, pose)
            pinhole.keyframe_insert(data_path='rotation_quaternion', frame=index)

        self._scene.frame_end = self._scene.frame_start + len(data['poses']) - 1
        self._scene.frame_set(self._scene.frame_start)
        self.select_camera(pinhole, data['frame_size'])
        for screen in bpy.data.screens:
            for area in screen.areas:
                if area.type == 'VIEW_3D':
                    area.spaces.active.region_3d.view_perspective = 'CAMERA'

        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(path), relative_remap=True)
