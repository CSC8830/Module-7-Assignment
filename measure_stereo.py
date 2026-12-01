import cv2
import numpy as np

# Load calibration data
data = np.load('stereo_params.npz')
mtx_l, dist_l = data['mtx_l'], data['dist_l']
mtx_r, dist_r = data['mtx_r'], data['dist_r']
B = float(np.linalg.norm(data['T']))  # Calibrated baseline in meters
f_x = float(mtx_l[0, 0])              # Calibrated horizontal focal length (pixels)
f_y = float(mtx_l[1, 1])              # Calibrated vertical focal length (pixels)

def undistort_images(img_l, img_r):
    undist_l = cv2.undistort(img_l, mtx_l, dist_l)
    undist_r = cv2.undistort(img_r, mtx_r, dist_r)
    return undist_l, undist_r

def get_clicked_points(img, window_name, num_points):
    pts = []
    clone = img.copy()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    h, w = img.shape[:2]
    scale = min(1000 / w, 800 / h)
    cv2.resizeWindow(window_name, int(w * scale), int(h * scale))

    def click_event(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < num_points:
            pts.append((x, y))
            cv2.circle(clone, (x, y), 25, (0, 255, 0), -1)
            cv2.imshow(window_name, clone)

    cv2.imshow(window_name, clone)
    cv2.setMouseCallback(window_name, click_event)
    print(f"Click {num_points} point(s) on '{window_name}', then press any key.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return np.array(pts, dtype=np.float32)

def measure_object(left_path, right_path, shape_type='rectangle', num_vertices=4):
    img_l = cv2.imread(left_path)
    img_r = cv2.imread(right_path)
    if img_l is None or img_r is None:
        raise FileNotFoundError(f"Could not load '{left_path}' or '{right_path}'.")

    undist_l, undist_r = undistort_images(img_l, img_r)

    # 1. Estimate Depth (Z) using a matching point on the object
    pt_l = get_clicked_points(undist_l, "Left Image - Click Object Corner/Point", 1)
    pt_r = get_clicked_points(undist_r, "Right Image - Click SAME Point", 1)

    # Horizontal disparity (use abs(pt_l[0, 0] - pt_r[0, 0]) for pure horizontal slide)
    disparity = float(np.linalg.norm(pt_l - pt_r))
    if disparity == 0:
        raise ValueError("Disparity is 0. Make sure you clicked the same object in both views.")

    Z = (f_x * B) / disparity
    print(f"\nCalibrated Baseline (B): {B:.4f} m | Disparity: {disparity:.1f} px")
    print(f"Estimated Depth (Z): {Z:.4f} meters")

    # 2. Measure 2D Dimensions on the Undistorted Left Image
    def real_distance(p1, p2):
        dx_m = ((p2[0] - p1[0]) * Z) / f_x
        dy_m = ((p2[1] - p1[1]) * Z) / f_y
        return float(np.hypot(dx_m, dy_m))

    if shape_type == 'rectangle':
        pts = get_clicked_points(undist_l, "Click 3 Corners (Top-Left, Top-Right, Bottom-Right)", 3)
        width = real_distance(pts[0], pts[1])
        height = real_distance(pts[1], pts[2])
        print(f"Rectangle Dimensions -> Width: {width:.4f} m, Width/Height: {height:.4f} m")
        return Z, (width, height)

    elif shape_type == 'circle':
        pts = get_clicked_points(undist_l, "Click 2 Opposite Points Across Circle Diameter", 2)
        diameter = real_distance(pts[0], pts[1])
        print(f"Circle Dimension -> Diameter: {diameter:.4f} m")
        return Z, (diameter,)

    elif shape_type == 'polygon':
        pts = get_clicked_points(undist_l, f"Click all {num_vertices} Polygon Vertices in Order", num_vertices)
        edges = []
        for i in range(num_vertices):
            edge_len = real_distance(pts[i], pts[(i + 1) % num_vertices])
            edges.append(edge_len)
            print(f"Edge {i+1} length: {edge_len:.4f} m")
        return Z, edges

measure_object('test_left.jpg', 'test_right.jpg', shape_type='rectangle')
