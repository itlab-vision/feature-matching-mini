import argparse
import fnmatch
import json
import logging
import math
import re
import sys
import numpy as np
import tempfile
import tomllib
from datetime import date, time
from hashlib import sha256
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from samples.panorama_dataset.geometry import PanoramaGeometry  # noqa: E402, F401
from samples.panorama_dataset.scene import BlenderScene  # noqa: E402, F401


DEFAULT_CONFIG = Path(__file__).resolve().with_name('config.toml')
logging.basicConfig(level=logging.INFO, format='[ %(levelname)s ] %(message)s')
logger = logging.getLogger(__name__)


def parse_args(argv):
    parser = argparse.ArgumentParser(description='Generate Blender panorama renders and cyclic homographies.')
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG,
                        help='TOML or JSON generation config')
    parser.add_argument('--input', type=Path,
                        help='Override the model root or select one model file')
    parser.add_argument('--output', type=Path,
                        help='Override the dataset output directory')
    parser.add_argument('--input-format', choices=('models', 'toolbox'))
    parser.add_argument('--scene', action='append',
                        help='Select a scene ID; repeat to select multiple')
    parser.add_argument('--variant', action='append',
                        help='Select a variant; repeat to select multiple')
    parser.add_argument('--threads', type=int, help='Maximum Blender CPU render threads')
    parser.add_argument('--skip-existing', action='store_true',
                        help='Skip matching completed variants')
    parser.add_argument('--preview', type=Path,
                        help='Save an editable .blend for exactly one scene and variant')

    return parser.parse_args(argv)


def merge_settings(base, override):
    result = base.copy()
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            value = merge_settings(result[key], value)
        result[key] = value
    return result


def select_surface_materials(palettes, scene_id):
    seed = palettes['seed']
    selected = {}

    for surface in ('floor', 'wall', 'ceiling'):
        choices = palettes.get(surface, [])
        if not choices:
            continue

        material_key = f'{seed}/{scene_id}/{surface}'.encode()
        digest = sha256(material_key).digest()
        choice_index = int.from_bytes(digest[:8], 'big') % len(choices)
        selected[surface] = choices[choice_index]

    return selected


def vector(value, length, label):
    if not isinstance(value, list) or len(value) != length:
        raise ValueError(f'{label} must contain {length} finite numbers')

    for part in value:
        if type(part) not in (int, float) or not math.isfinite(part):
            raise ValueError(f'{label} must contain {length} finite numbers')

    return value


def render_sizes(settings):
    frame_size = vector(settings['frame_size'], 2, 'frame_size')
    pano_size = vector(settings['panorama_size'], 2, 'panorama_size')

    dimensions = frame_size + pano_size
    if any(type(dimension) is not int or not 4 <= dimension <= 65536 for dimension in dimensions):
        raise ValueError('Render dimensions must be integers between 4 and 65536')

    if pano_size[0] != 2 * pano_size[1]:
        raise ValueError('panorama_size must have aspect ratio 2:1')
    return frame_size, pano_size


def view_angles(settings):
    if 'position_world' in settings:
        vector(settings['position_world'], 3, 'position_world')
    else:
        position = vector(settings['position_relative'], 3, 'position_relative')
        if not all(0 < part < 1 for part in position):
            raise ValueError('position_relative entries must lie strictly between 0 and 1')

    if 'yaw_offsets_deg' in settings:
        offsets = settings['yaw_offsets_deg']
        if not isinstance(offsets, list) or len(offsets) < 3:
            raise ValueError('yaw_offsets_deg must be an array of 3+ angles')

        vector(offsets, len(offsets), 'yaw_offsets_deg')
        increasing = all(target > source for source, target in zip(offsets, offsets[1:]))
        if offsets[0] != 0 or offsets[-1] >= 360 or not increasing:
            raise ValueError('yaw_offsets_deg must start at 0, increase and stay below 360')
    else:
        count = settings['view_count']
        if type(count) is not int or count < 3:
            raise ValueError('camera.view_count must be an integer >= 3')
        offsets = [360 * index / count for index in range(count)]

    camera_angles = [settings[key] for key in ('yaw_start_deg', 'pitch_deg', 'roll_deg')]
    yaw, pitch, roll = vector(camera_angles, 3, 'camera angles')
    if not -90 < pitch < 90:
        raise ValueError('camera.pitch_deg must lie between -90 and 90 degrees')

    yaw_direction = settings.get('yaw_direction', 'right')
    if yaw_direction == 'right':
        return [(yaw - offset, pitch, roll) for offset in offsets]
    if yaw_direction == 'left':
        return [(yaw + offset, pitch, roll) for offset in offsets]
    raise ValueError('camera.yaw_direction must be right or left')


def compute_geometry(camera, frame_size, angles, minimum_overlap):
    source_indices = np.arange(len(angles))
    destination_indices = np.roll(source_indices, -1)
    k, poses, cv_poses, _, homographies = PanoramaGeometry.calibrate(
        frame_size, camera.lens, camera.sensor_width, angles, pairs=(source_indices, destination_indices)
    )

    inverse_homographies = np.linalg.inv(homographies)
    neighbor_pairs = zip(source_indices, destination_indices, homographies, inverse_homographies)
    for source, target, forward, backward in neighbor_pairs:
        forward_overlap = PanoramaGeometry.overlap_fraction(forward, frame_size)
        backward_overlap = PanoramaGeometry.overlap_fraction(backward, frame_size)
        overlap = min(forward_overlap, backward_overlap)
        if overlap < minimum_overlap or overlap <= 0:
            raise ValueError(f'Overlap {source} ↔ {target}: {overlap:.1%}; increase view count or field of view')

    panorama_rotation = PanoramaGeometry.panorama_rotation(k, cv_poses[0])
    return poses, homographies, panorama_rotation


def prepare_scene(sources, settings, threads):
    camera_settings = settings['camera']
    frame_size, pano_size = render_sizes(settings['render'])
    angles = view_angles(camera_settings)
    focal, sensor, overlap = vector(
        [camera_settings[k] for k in ('focal_mm', 'sensor_width_mm', 'min_neighbor_overlap')], 3, 'camera optics'
    )
    if focal <= 0 or sensor <= 0 or not 0 <= overlap <= 1:
        raise ValueError('Focal length and sensor width must be positive and overlap must lie in [0, 1]')

    scene = BlenderScene.load(sources)
    bounds = scene.model_bounds()
    center = scene.camera_center(bounds, camera_settings)
    lighting = settings['lighting']
    surface_materials = settings.get('surface_materials', {})
    light_bounds = bounds
    if surface_materials or lighting.get('use_room_height'):
        surfaces, room_bounds = scene.room_surfaces(bounds)
        if surface_materials:
            scene.apply_surface_materials(bounds, room_bounds, surfaces, surface_materials)
        if lighting.get('use_room_height'):
            light_bounds = room_bounds

    for rule in settings.get('materials', []):
        scene.override_material(bounds, rule)
    scene.set_lighting(light_bounds, lighting)
    scene.setup_render(settings['render'], lighting, threads)

    pinhole, pano = scene.make_cameras(bounds, center, camera_settings)
    focal_is_valid = math.isclose(pinhole.data.lens, focal, rel_tol=1e-6)
    sensor_is_valid = math.isclose(pinhole.data.sensor_width, sensor, rel_tol=1e-6)
    if not focal_is_valid or not sensor_is_valid:
        raise ValueError("Focal length or sensor width is outside Blender's supported range")

    poses, homographies, pano_rotation = compute_geometry(pinhole.data, frame_size, angles, overlap)
    scene.orient(pano, pano_rotation)
    scene.orient(pinhole, poses[0])
    return scene, pinhole, pano, {
        'position_world': list(pinhole.location),
        'frame_size': frame_size,
        'panorama_size': pano_size,
        'poses': poses,
        'homographies': homographies,
    }


def snapshot_config(root, output, input_format, scene_id, variant, settings):
    return {
        'input': str(root),
        'output': str(output),
        'input_format': input_format,
        'scenes': [scene_id],
        'defaults': settings,
        'variants': {variant: {}},
    }


def homography_files(count):
    return [f"{source:03d}_to_{(source + 1) % count:03d}.npy" for source in range(count)]


def resolve_material_image(rule, config_dir):
    if 'image' not in rule:
        return rule

    resolved_rule = rule.copy()
    resolved_rule['image'] = str((config_dir / rule['image']).resolve())
    return resolved_rule


def toml_value(value):
    if isinstance(value, dict):
        fields = [f'{toml_value(key)} = {toml_value(item)}' for key, item in value.items()]
        return '{ ' + ', '.join(fields) + ' }'
    if isinstance(value, list):
        return '[' + ', '.join(map(toml_value, value)) + ']'
    if isinstance(value, (date, time)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False).replace('\x7f', '\\u007f')


def toml_tables(values, path='', array_item=False):
    fields, children = [], []
    for name, value in values.items():
        key = name if re.fullmatch(r'[a-zA-Z0-9_-]+', name) else toml_value(name)
        child_path = f"{path}.{key}" if path else key

        if isinstance(value, dict):
            children.extend(toml_tables(value, child_path))
        elif isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
            for item in value:
                children.extend(toml_tables(item, child_path, array_item=True))
        else:
            fields.append(f"{key} = {toml_value(value)}")
    if path:
        fields.insert(0, f"[[{path}]]" if array_item else f"[{path}]")
    if fields:
        yield '\n'.join(fields)
    yield from children


def save_config(path, config):
    document = '\n\n'.join(toml_tables(config)) + '\n'
    path.write_text(document, encoding='utf-8')


def can_skip(target, config, sources):
    saved_config = target / 'config.toml'
    if not saved_config.is_file() or tomllib.loads(saved_config.read_text(encoding='utf-8')) != config:
        return False

    settings = config['defaults']
    rules = [*settings.get('materials', []), *settings.get('surface_materials', {}).values()]
    inputs = sources + [Path(rule['image']) for rule in rules if 'image' in rule]
    config_mtime = saved_config.stat().st_mtime_ns
    if any(path.stat().st_mtime_ns > config_mtime for path in inputs):
        return False

    count = len(view_angles(settings['camera']))
    expected_images = ['panorama_gt.png']
    expected_images.extend(f'frames/{index:03d}.png' for index in range(count))
    matrix_files = {file.name for file in (target / 'homographies').glob('*.npy') if file.is_file()}

    if matrix_files != set(homography_files(count)):
        return False

    return all((target / name).is_file() for name in expected_images)


def render_variant(args, sources, config, target, scene_id, variant):
    if not args.preview and target.exists():
        if args.skip_existing and can_skip(target, config, sources):
            logger.info('Skip %s/%s', scene_id, variant)
            return
        raise FileExistsError(f"Output already exists at {target}; choose a different output or variant name")

    scene, pinhole, pano, data = prepare_scene(sources, config['defaults'], args.threads)
    if args.preview:
        scene.save_preview(args.preview.resolve(), pinhole, data)
        return
    logger.info('Rendering %s/%s from %s', scene_id, variant, data['position_world'])
    target.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='.panorama-', dir=target.parent) as tmp:
        staging = Path(tmp) / 'variant'
        (staging / 'frames').mkdir(parents=True)

        for index, pose in enumerate(data['poses']):
            file = f"frames/{index:03d}.png"
            scene.orient(pinhole, pose)
            scene.render_png(pinhole, data['frame_size'], staging / file)

        scene.render_png(pano, data['panorama_size'], staging / 'panorama_gt.png')
        matrix_dir = staging / 'homographies'
        matrix_dir.mkdir()
        matrix_names = homography_files(len(data['poses']))
        for name, matrix in zip(matrix_names, data['homographies']):
            np.save(matrix_dir / name, matrix, allow_pickle=False)

        save_config(staging / 'config.toml', config)
        if target.exists():
            raise FileExistsError(f"Output was created by another process at {target}")
        staging.rename(target)


def main(argv=None):
    if argv is None:
        argv = []
        if '--' in sys.argv:
            separator = sys.argv.index('--')
            argv = sys.argv[separator + 1:]

    args = parse_args(argv)
    if args.threads is not None and not 1 <= args.threads <= 1024:
        raise ValueError('--threads must be between 1 and 1024')

    config_path = args.config.resolve()
    config_text = config_path.read_text(encoding='utf-8')
    if config_path.suffix.lower() == '.json':
        config = json.loads(config_text)
    else:
        config = tomllib.loads(config_text)

    root = (args.input or config_path.parent / config['input']).resolve()
    output = (args.output or config_path.parent / config['output']).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Input does not exist: {root}")
    if not args.preview and root.is_dir() and output.is_relative_to(root):
        raise ValueError('Keep the dataset output outside the input scene directory')

    input_format = args.input_format or config.get('input_format', 'models')
    jobs = list(BlenderScene.discover(root, input_format))
    scene_ids = {name for name, _ in jobs}
    if len(scene_ids) != len(jobs):
        raise ValueError('Input scene IDs collide; use unique basenames within each directory')

    variants = config['variants']
    selected_scenes = set(args.scene or config.get('scenes', scene_ids))
    selected_variants = list(dict.fromkeys(args.variant or variants))
    unknown_scenes = selected_scenes - scene_ids
    if unknown_scenes:
        raise ValueError(f"Unknown scene IDs: {sorted(unknown_scenes)}")

    unknown_variants = set(selected_variants) - variants.keys()
    if unknown_variants:
        raise ValueError(f"Unknown variants: {sorted(unknown_variants)}")
    if not selected_scenes or not selected_variants:
        raise ValueError(f"No scenes or variants to render for {root}")
    if args.preview and (len(selected_scenes) != 1 or len(selected_variants) != 1):
        raise ValueError('--preview needs one scene and one variant; select with --scene and --variant')
    if any(not re.fullmatch(r'[a-zA-Z0-9_-]+', variant) for variant in selected_variants):
        raise ValueError('Variant names may contain only letters, digits, underscores and hyphens')

    failed = []
    for scene_id, sources in jobs:
        if scene_id not in selected_scenes:
            continue
        for variant in selected_variants:
            settings = merge_settings(config['defaults'], variants[variant])
            settings = merge_settings(settings, config.get('scene_overrides', {}).get(scene_id, {}))
            settings['camera'] = settings['camera'].copy()
            settings['camera'].setdefault('yaw_direction', 'right')
            settings['materials'] = [
                resolve_material_image(rule, config_path.parent)
                for rule in settings.get('materials', [])
                if fnmatch.fnmatchcase(scene_id, rule.get('scene', '*'))
            ]

            try:
                palettes = settings.pop('surface_palettes', None)
                if palettes:
                    settings['surface_materials'] = select_surface_materials(palettes, scene_id)

                if 'surface_materials' in settings:
                    settings['surface_materials'] = {
                        surface: resolve_material_image(rule, config_path.parent)
                        for surface, rule in settings['surface_materials'].items()
                    }

                config_snapshot = snapshot_config(root, output, input_format, scene_id, variant, settings)
                target = output / scene_id / variant
                render_variant(args, sources, config_snapshot, target, scene_id, variant)
            except Exception:
                logger.exception('Failed to render %s/%s', scene_id, variant)
                failed.append(f'{scene_id}/{variant}')

    if failed:
        raise RuntimeError(f"{len(failed)} failed scene variants: {', '.join(failed)}")


if __name__ == '__main__':
    sys.exit(main() or 0)
