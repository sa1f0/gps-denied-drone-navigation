import cv2
import numpy as np
import os

def calculate_drone_offset(drone_img_path, sat_img_path, gsd_meters_per_pixel=0.3):
    # 1. Load Images in Grayscale
    img_drone = cv2.imread(drone_img_path, cv2.IMREAD_GRAYSCALE)
    img_sat = cv2.imread(sat_img_path, cv2.IMREAD_GRAYSCALE)

    if img_drone is None or img_sat is None:
        print("Error: Could not load images.")
        return

    # 2. Extract SIFT Features (The Anchors)
    sift = cv2.SIFT_create()
    kp_drone, des_drone = sift.detectAndCompute(img_drone, None)
    kp_sat, des_sat = sift.detectAndCompute(img_sat, None)

    # 3. Feature Matching (FLANN is faster and more accurate than Brute Force)
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    matches = flann.knnMatch(des_drone, des_sat, k=2)

    # 4. Lowe's Ratio Test (Kill the bad matches)
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    print(f"Found {len(good_matches)} solid geometric matches.")

    if len(good_matches) < 10:
        print("Not enough matches to calculate a safe homography. Drone must rely on IMU.")
        return

    # 5. Calculate Homography (The Perspective Warp)
    src_pts = np.float32([kp_drone[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_sat[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # RANSAC cleans out the remaining wild outliers
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    # 6. Project the Drone's Center Pixel
    h, w = img_drone.shape
    drone_center = np.float32([[[w / 2, h / 2]]])
    
    # Mathematically warp the center pixel onto the satellite map
    mapped_center = cv2.perspectiveTransform(drone_center, H)
    sat_center_x, sat_center_y = mapped_center[0][0]

    # Calculate actual center of satellite image
    sat_h, sat_w = img_sat.shape
    true_sat_center_x, true_sat_center_y = sat_w / 2, sat_h / 2

    # Calculate pixel delta
    dx_pixels = sat_center_x - true_sat_center_x
    dy_pixels = sat_center_y - true_sat_center_y

    # Calculate Metric Offset
    offset_x_meters = dx_pixels * gsd_meters_per_pixel
    offset_y_meters = dy_pixels * gsd_meters_per_pixel

    print("-" * 40)
    print(f"Center Pixel Shift: X: {dx_pixels:.1f}px, Y: {dy_pixels:.1f}px")
    print(f"Physical Offset:    Right: {offset_x_meters:.2f}m, Down: {offset_y_meters:.2f}m")
    print("-" * 40)

    # Optional: Draw the matches so you can see the math working
    draw_params = dict(matchColor=(0, 255, 0), singlePointColor=None, matchesMask=mask.ravel().tolist(), flags=2)
    img_matches = cv2.drawMatches(img_drone, kp_drone, img_sat, kp_sat, good_matches, None, **draw_params)
    
    # Resize for viewing
    img_matches_resized = cv2.resize(img_matches, (1200, 600))
    cv2.imshow("Geometric Anchor Matches", img_matches_resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # Point this at one of your successful Hong Kong pairs!
    DRONE_IMG = "data/hong_kong/images/drone perspective/kowloon park/1 kowloon park.png"
    SAT_IMG = "data/hong_kong/images/satelite/kowloon park/kowloon park 1.png"
    calculate_drone_offset(DRONE_IMG, SAT_IMG)