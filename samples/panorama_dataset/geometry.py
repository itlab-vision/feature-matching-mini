import numpy as np


class PanoramaGeometry:
    @staticmethod
    def rotation(yaw, pitch, roll, dtype=np.float64):
        yaw, tilt, roll = np.deg2rad(np.array([yaw, 90 + pitch, roll], dtype=dtype))
        cos_yaw, cos_tilt, cos_roll = np.cos([yaw, tilt, roll])
        sin_yaw, sin_tilt, sin_roll = np.sin([yaw, tilt, roll])

        heading = np.array([[cos_yaw, -sin_yaw, 0], [sin_yaw, cos_yaw, 0], [0, 0, 1]], dtype=dtype)
        elevation = np.array([[1, 0, 0], [0, cos_tilt, -sin_tilt], [0, sin_tilt, cos_tilt]], dtype=dtype)
        bank = np.array([[cos_roll, -sin_roll, 0], [sin_roll, cos_roll, 0], [0, 0, 1]], dtype=dtype)

        return heading @ elevation @ bank

    @classmethod
    def calibrate(cls, size, focal_mm, sensor_mm, angles, dtype=np.float64, *, pairs=None):
        width, height = size
        focal_px = dtype(focal_mm) / dtype(sensor_mm) * dtype(width)
        center_x = (width - 1) / 2
        center_y = (height - 1) / 2

        k = np.array(
            [[focal_px, 0, center_x], [0, focal_px, center_y], [0, 0, 1]],
            dtype=dtype,
        )

        blender_poses = np.stack([cls.rotation(*angle, dtype=dtype) for angle in angles])
        cv_poses = blender_poses * np.array([1, -1, -1], dtype=dtype)
        world_to_cv = cv_poses.transpose(0, 2, 1)

        if pairs is None:
            rotations = world_to_cv[:, None] @ cv_poses[None, :]
        else:
            source_indices, destination_indices = pairs
            rotations = world_to_cv[destination_indices] @ cv_poses[source_indices]

        homographies = k @ rotations @ np.linalg.inv(k)
        return k, blender_poses, cv_poses, rotations, homographies

    @classmethod
    def panorama_rotation(cls, k, first_cv_pose):
        ray = first_cv_pose @ np.linalg.solve(k, [-0.5, k[1, 2], 1])
        seam_yaw = np.rad2deg(np.arctan2(-ray[0], ray[1]))
        return cls.rotation(seam_yaw + 180, 0, 0)

    @staticmethod
    def closure_errors(rotations, homographies):
        identity = np.eye(3, dtype=homographies.dtype)
        r_chain, h_chain = identity, identity

        for source in range(len(homographies)):
            target = (source + 1) % len(homographies)
            r_chain = rotations[target, source] @ r_chain
            h_chain = homographies[target, source] @ h_chain

        return {
            'R_chain_minus_I': float(np.linalg.norm(r_chain - identity)),
            'H_chain_minus_I': float(np.linalg.norm(h_chain / h_chain[2, 2] - identity)),
        }

    @staticmethod
    def clip_polygon(polygon, plane):
        if not polygon:
            return []
        result = []
        previous = polygon[-1]
        previous_distance = plane @ previous

        for current in polygon:
            distance = plane @ current
            if (previous_distance >= 0) != (distance >= 0):
                ratio = previous_distance / (previous_distance - distance)
                result.append(previous + ratio * (current - previous))

            if distance >= 0:
                result.append(current)
            previous, previous_distance = current, distance

        return result

    @classmethod
    def overlap_fraction(cls, h, size):
        width, height = size
        left, top, right, bottom = -0.5, -0.5, width - 0.5, height - 0.5
        corners = ((left, top), (right, top), (right, bottom), (left, bottom))
        polygon = [np.array([x, y, 1.0]) for x, y in corners]

        projected_x, projected_y, depth = h
        planes = (depth, projected_x - left * depth, right * depth - projected_x,
                  projected_y - top * depth, bottom * depth - projected_y)

        for plane in planes:
            polygon = cls.clip_polygon(polygon, plane)
        if len(polygon) < 3:
            return 0.0

        x, y = np.array(polygon)[:, :2].T
        area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
        return float(np.clip(area / (width * height), 0.0, 1.0))
