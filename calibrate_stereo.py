import cv2
import numpy as np
import glob

# 1. Checkerboard settings (internal corners for a 6x9 square grid)
CHECKERBOARD = (5, 8)
SQUARE_SIZE = 0.023  # meters (update this to match your measured square width in meters)

# Prepare 3D object points: (0,0,0), (1,0,0), (2,0,0) ...
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2) * SQUARE_SIZE

objpoints = []    # 3D points in real-world space
imgpoints_l = []  # 2D points in left image plane
imgpoints_r = []  # 2D points in right image plane

images_left = sorted(glob.glob('calib_left/*.jpg'))
images_right = sorted(glob.glob('calib_right/*.jpg'))

if len(images_left) == 0 or len(images_left) != len(images_right):
    raise RuntimeError(f"Found {len(images_left)} left and {len(images_right)} right images. Ensure both folders have matching .jpg counts.")

img_shape = None
valid_pairs = 0

for img_l_path, img_r_path in zip(images_left, images_right):
    img_l = cv2.imread(img_l_path)
    img_r = cv2.imread(img_r_path)
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    if img_shape is None:
        img_shape = gray_l.shape[::-1]

    ret_l, corners_l = cv2.findChessboardCorners(gray_l, CHECKERBOARD, None)
    ret_r, corners_r = cv2.findChessboardCorners(gray_r, CHECKERBOARD, None)

    if ret_l and ret_r:
        valid_pairs += 1
        objpoints.append(objp)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_l = cv2.cornerSubPix(gray_l, corners_l, (11, 11), (-1, -1), criteria)
        corners_r = cv2.cornerSubPix(gray_r, corners_r, (11, 11), (-1, -1), criteria)
        imgpoints_l.append(corners_l)
        imgpoints_r.append(corners_r)
    else:
        print(f"Skipping pair (corners not found): {img_l_path} & {img_r_path}")

print(f"Successfully detected checkerboard in {valid_pairs}/{len(images_left)} pairs.")

# 2. Calibrate individual cameras
_, mtx_l, dist_l, _, _ = cv2.calibrateCamera(objpoints, imgpoints_l, img_shape, None, None)
_, mtx_r, dist_r, _, _ = cv2.calibrateCamera(objpoints, imgpoints_r, img_shape, None, None)

# 3. Stereo calibration
flags = cv2.CALIB_FIX_INTRINSIC
ret, mtx_l, dist_l, mtx_r, dist_r, R, T, E, F = cv2.stereoCalibrate(
    objpoints, imgpoints_l, imgpoints_r,
    mtx_l, dist_l, mtx_r, dist_r, img_shape, flags=flags
)

# 4. Stereo rectification (alpha=1 prevents over-cropping/zooming)
R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(
    mtx_l, dist_l, mtx_r, dist_r, img_shape, R, T, alpha=1
)

# 5. Save parameters for measure_stereo.py
np.savez(
    'stereo_params.npz',
    mtx_l=mtx_l, dist_l=dist_l,
    mtx_r=mtx_r, dist_r=dist_r,
    R1=R1, R2=R2, P1=P1, P2=P2, Q=Q, T=T
)

print("Calibration complete. Baseline (m):", np.linalg.norm(T))
