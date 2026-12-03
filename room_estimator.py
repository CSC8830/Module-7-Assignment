import cv2
import numpy as np
import open3d as o3d


class RoomDimensionEstimator:

    def __init__(self, Q_matrix, scale_to_meters=1.0):
        """
        Q_matrix: 4x4 disparity-to-depth mapping matrix
        scale_to_meters: Factor to convert calibration units into meters
        """
        self.Q = Q_matrix
        self.scale = scale_to_meters
        self.global_pcd = o3d.geometry.PointCloud()

        # Initialize StereoSGBM matcher
        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=16 * 6,  # Must be divisible by 16
            blockSize=5,
            P1=8 * 3 * 5**2,
            P2=32 * 3 * 5**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
        )

    def frame_to_point_cloud(self, left_rect, right_rect):
        """Converts a rectified stereo frame pair into an Open3D PointCloud."""
        gray_l = cv2.cvtColor(left_rect, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(right_rect, cv2.COLOR_BGR2GRAY)

        # Compute disparity and convert to float32
        disparity = self.stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0

        # Reproject to 3D space and apply unit scaling to ensure meters
        points_3d = cv2.reprojectImageTo3D(disparity, self.Q) * self.scale
        colors = cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB)

        # Ensure Z depth is positive (handles inverted T vector sign from calibration)
        valid_disp = points_3d[disparity > 0]
        if len(valid_disp) > 0 and np.median(valid_disp[:, 2]) < 0:
            points_3d = -points_3d

        # Filter out invalid depth values and distant noise (> 10 meters)
        mask = (disparity > 0) & (points_3d[:, :, 2] > 0.2) & (points_3d[:, :, 2] < 10.0)
        valid_points = points_3d[mask]
        valid_colors = colors[mask] / 255.0

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(valid_points)
        pcd.colors = o3d.utility.Vector3dVector(valid_colors)

        # Downsample to 5cm voxels to speed up alignment and reduce noise
        return pcd.voxel_down_sample(voxel_size=0.05)

    def register_frame(self, new_pcd):
        """Aligns the current frame's point cloud to the global room map using ICP."""
        if len(new_pcd.points) < 100:
            return

        if len(self.global_pcd.points) == 0:
            self.global_pcd = new_pcd
            return

        new_pcd.estimate_normals()
        self.global_pcd.estimate_normals()

        threshold = 0.08
        reg_p2p = o3d.pipelines.registration.registration_icp(
            new_pcd,
            self.global_pcd,
            threshold,
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        )
        new_pcd.transform(reg_p2p.transformation)
        self.global_pcd += new_pcd
        self.global_pcd = self.global_pcd.voxel_down_sample(voxel_size=0.05)

    def _rotation_matrix_from_vectors(self, vec1, vec2):
        """Finds the rotation matrix that aligns vec1 to vec2."""
        a = vec1 / np.linalg.norm(vec1)
        b = vec2 / np.linalg.norm(vec2)
        v = np.cross(a, b)
        c = np.dot(a, b)
        s = np.linalg.norm(v)
        if s < 1e-8:
            return np.eye(3) if c > 0 else -np.eye(3)
        kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s**2))

    def compute_leveled_room_dimensions(self):
        """
        Levels the point cloud using the dominant horizontal plane (floor/ceiling),
        then computes Height and a 2D Minimum Bounding Rectangle for Width & Length.
        """
        if len(self.global_pcd.points) < 500:
            return []

        # Remove statistical noise outliers before measuring
        clean_pcd, _ = self.global_pcd.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )

        # Find the largest plane (typically floor or ceiling) to level the room
        plane_model, _ = clean_pcd.segment_plane(
            distance_threshold=0.05, ransac_n=3, num_iterations=1000
        )
        normal = np.array(plane_model[:3])
        normal = normal / np.linalg.norm(normal)

        # Rotate point cloud so the detected plane normal aligns with the Y-axis [0, 1, 0]
        target_up = np.array([0.0, 1.0, 0.0])
        if np.dot(normal, target_up) < 0:
            normal = -normal
        R = self._rotation_matrix_from_vectors(normal, target_up)

        points = np.asarray(clean_pcd.points)
        leveled_points = points @ R.T

        # 1. Calculate Height (using 2nd to 98th percentile along Y to ignore stray noise)
        y_min, y_max = np.percentile(leveled_points[:, 1], [2, 98])
        height = float(y_max - y_min)

        # 2. Project onto 2D floor plane (X, Z) and trim extreme 2% edge outliers
        xz_points = leveled_points[:, [0, 2]]
        x_low, x_high = np.percentile(xz_points[:, 0], [2, 98])
        z_low, z_high = np.percentile(xz_points[:, 1], [2, 98])
        mask = (
            (xz_points[:, 0] >= x_low)
            & (xz_points[:, 0] <= x_high)
            & (xz_points[:, 1] >= z_low)
            & (xz_points[:, 1] <= z_high)
        )
        filtered_xz = xz_points[mask].astype(np.float32)

        # Fit an oriented 2D minimum bounding rectangle around the floorplan
        rect = cv2.minAreaRect(filtered_xz)
        width, length = rect[1]

        dimensions = sorted([round(height, 2), round(float(width), 2), round(float(length), 2)])
        return dimensions


# --- Main Execution ---
if __name__ == "__main__":
    # 1. Load your saved calibration matrices
    try:
        calib = np.load("stereo_params.npz")
        mtx_l, dist_l = calib["mtx_l"], calib["dist_l"]
        mtx_r, dist_r = calib["mtx_r"], calib["dist_r"]
        R1, R2 = calib["R1"], calib["R2"]
        P1, P2 = calib["P1"], calib["P2"]
        Q = calib["Q"]
        T = calib["T"]
        print("Loaded calibration parameters successfully.")
    except FileNotFoundError:
        print("Error: 'stereo_params.npz' not found.")
        exit()

    # Automatically check if calibration baseline T is in millimeters or meters
    baseline = np.linalg.norm(T)
    if baseline > 1.0:
        print(f"Detected baseline of {baseline:.2f} (millimeters). Scaling 3D points to meters.")
        scale_factor = 0.001
    else:
        print(f"Detected baseline of {baseline:.4f} meters.")
        scale_factor = 1.0

    estimator = RoomDimensionEstimator(Q, scale_to_meters=scale_factor)

    # 2. Open video streams (Update filenames if needed)
    cap_left = cv2.VideoCapture("left_camera.mp4")
    cap_right = cv2.VideoCapture("right_camera.mp4")

    if not cap_left.isOpened() or not cap_right.isOpened():
        print("Error: Could not open video files. Check your filenames.")
        exit()

    # 3. Compute rectification maps using the video's frame resolution
    width = int(cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))
    image_size = (width, height)

    map_lx, map_ly = cv2.initUndistortRectifyMap(
        mtx_l, dist_l, R1, P1, image_size, cv2.CV_32FC1
    )
    map_rx, map_ry = cv2.initUndistortRectifyMap(
        mtx_r, dist_r, R2, P2, image_size, cv2.CV_32FC1
    )

    # Optional: Adjust frame offset if one video started slightly earlier than the other
    LEFT_FRAME_OFFSET = 50
    for _ in range(LEFT_FRAME_OFFSET):
        cap_left.read()

    print("Processing video frames...")
    frame_count = 0
    while cap_left.isOpened() and cap_right.isOpened():
        ret_l, frame_l = cap_left.read()
        ret_r, frame_r = cap_right.read()
        if not ret_l or not ret_r:
            break

        # Process every 5th frame for tighter overlap and less drift
        if frame_count % 5 == 0:
            rect_l = cv2.remap(frame_l, map_lx, map_ly, cv2.INTER_LINEAR)
            rect_r = cv2.remap(frame_r, map_rx, map_ry, cv2.INTER_LINEAR)

            pcd = estimator.frame_to_point_cloud(rect_l, rect_r)
            estimator.register_frame(pcd)
            if frame_count % 25 == 0:
                print(f"Processed frame {frame_count} | Total 3D points: {len(estimator.global_pcd.points)}")

        frame_count += 1

    cap_left.release()
    cap_right.release()

    # 4. Visualize the reconstructed 3D room (Close the pop-up window to continue)
    print("Displaying 3D point cloud. Close the window to calculate dimensions...")
    o3d.visualization.draw_geometries([estimator.global_pcd])

    # 5. Calculate leveled room dimensions
    dims = estimator.compute_leveled_room_dimensions()
    print(f"\nEstimated Room Dimensions [Height, Width, Length] (meters): {dims}")
