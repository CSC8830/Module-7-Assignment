import cv2
import numpy as np
import open3d as o3d


class RoomDimensionEstimator:

    def __init__(self, Q_matrix):
        """
        Q_matrix: 4x4 disparity-to-depth mapping matrix obtained from cv2.stereoRectify()
        """
        self.Q = Q_matrix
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

        # Reproject to 3D space (in meters, assuming Q was calibrated in meters)
        points_3d = cv2.reprojectImageTo3D(disparity, self.Q)
        colors = cv2.cvtColor(left_rect, cv2.COLOR_BGR2RGB)

        # Filter out invalid depth values and distant noise (> 10 meters)
        mask = (disparity > 0) & (points_3d[:, :, 2] < 10.0)
        valid_points = points_3d[mask]
        valid_colors = colors[mask] / 255.0

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(valid_points)
        pcd.colors = o3d.utility.Vector3dVector(valid_colors)

        # Downsample to improve processing speed
        return pcd.voxel_down_sample(voxel_size=0.05)

    def register_frame(self, new_pcd):
        """Aligns the current frame's point cloud to the global room map using ICP."""
        if len(self.global_pcd.points) == 0:
            self.global_pcd = new_pcd
            return

        # Estimate normals for Point-to-Plane ICP
        new_pcd.estimate_normals()
        self.global_pcd.estimate_normals()

        # Iterative Closest Point (ICP) registration
        threshold = 0.05
        reg_p2p = o3d.pipelines.registration.registration_icp(
            new_pcd,
            self.global_pcd,
            threshold,
            np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        )
        new_pcd.transform(reg_p2p.transformation)
        self.global_pcd += new_pcd
        self.global_pcd = self.global_pcd.voxel_down_sample(voxel_size=0.03)

    def extract_planes(self, num_planes=6, distance_threshold=0.02):
        """Iteratively extracts major planes (walls, floor, ceiling) via RANSAC."""
        remaining_pcd = self.global_pcd
        planes = []

        for _ in range(num_planes):
            if len(remaining_pcd.points) < 500:
                break

            plane_model, inliers = remaining_pcd.segment_plane(
                distance_threshold=distance_threshold,
                ransac_n=3,
                num_iterations=1000,
            )
            # plane_model is [a, b, c, d] where ax + by + cz + d = 0
            planes.append(plane_model)

            # Remove extracted plane points to find the next surface
            remaining_pcd = remaining_pcd.select_by_index(inliers, invert=True)

        return planes

    def compute_room_dimensions(self, planes):
        """Finds parallel planes and calculates distances between them."""
        dimensions = []
        used = set()

        for i in range(len(planes)):
            if i in used:
                continue
            n1 = np.array(planes[i][:3])
            n1 = n1 / np.linalg.norm(n1)
            d1 = planes[i][3]

            for j in range(i + 1, len(planes)):
                if j in used:
                    continue
                n2 = np.array(planes[j][:3])
                n2 = n2 / np.linalg.norm(n2)
                d2 = planes[j][3]

                # Check if normals are nearly parallel (dot product close to 1 or -1)
                alignment = abs(np.dot(n1, n2))
                if alignment > 0.95:
                    # Align normal directions to compute accurate distance
                    if np.dot(n1, n2) < 0:
                        d2 = -d2
                    distance = abs(d1 - d2)
                    dimensions.append(round(distance, 2))
                    used.add(i)
                    used.add(j)
                    break

        return sorted(dimensions)  # Typically [Height, Width, Length]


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
        print("Loaded calibration parameters successfully.")
    except FileNotFoundError:
        print("Error: 'stereo_params.npz' not found.")
        exit()

    estimator = RoomDimensionEstimator(Q)

    # 2. Open video streams (Make sure these filenames match your actual video files!)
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

    print("Processing video frames...")
    frame_count = 0
    while cap_left.isOpened() and cap_right.isOpened():
        ret_l, frame_l = cap_left.read()
        ret_r, frame_r = cap_right.read()
        if not ret_l or not ret_r:
            break

        # Process every 10th frame (lower this to 3 or 5 if the camera moves quickly)
        if frame_count % 10 == 0:
            # Rectify images so stereo rows align horizontally
            rect_l = cv2.remap(frame_l, map_lx, map_ly, cv2.INTER_LINEAR)
            rect_r = cv2.remap(frame_r, map_rx, map_ry, cv2.INTER_LINEAR)

            pcd = estimator.frame_to_point_cloud(rect_l, rect_r)
            estimator.register_frame(pcd)
            print(f"Processed frame {frame_count} | Total 3D points: {len(estimator.global_pcd.points)}")

        frame_count += 1

    cap_left.release()
    cap_right.release()

    # 4. Visualize the reconstructed 3D room (Close the pop-up window to continue)
    print("Displaying 3D point cloud. Close the window to calculate dimensions...")
    o3d.visualization.draw_geometries([estimator.global_pcd])

    # 5. Extract walls/floor/ceiling and calculate dimensions
    detected_planes = estimator.extract_planes()
    dims = estimator.compute_room_dimensions(detected_planes)
    print(f"\nEstimated Room Dimensions (meters): {dims}")
