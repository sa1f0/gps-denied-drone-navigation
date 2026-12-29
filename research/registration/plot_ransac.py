import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def generate_ransac_presentation_visual(drone_img_path, sat_img_path, output_filename="output/ransac_showcase.png"):
    print(f"Loading images...\nDrone: {drone_img_path}\nSatellite: {sat_img_path}")
    
    # 1. Load images
    img1 = cv2.imread(drone_img_path) # Drone
    img2 = cv2.imread(sat_img_path)   # Satellite
    
    if img1 is None or img2 is None:
        print("Error: Could not load one or both images. Check your file paths.")
        return

    # Convert to RGB for matplotlib and Grayscale for SIFT
    img1_rgb = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 2. Initialize SIFT
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1_gray, None)
    kp2, des2 = sift.detectAndCompute(img2_gray, None)

    # 3. FLANN based matching
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # 4. Apply Lowe's Ratio Test (0.80 as per your methodology)
    good_matches = []
    for m, n in matches:
        if m.distance < 0.80 * n.distance:
            good_matches.append(m)

    print(f"Found {len(good_matches)} raw SIFT matches (Lowe's Ratio = 0.80).")

    # 5. Extract coordinates for RANSAC
    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # 6. Execute RANSAC to find the Homography matrix
    # The mask will contain 1 for inliers (good) and 0 for outliers (bad)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    matchesMask = mask.ravel().tolist()
    
    inlier_count = sum(matchesMask)
    outlier_count = len(matchesMask) - inlier_count
    print(f"RANSAC Complete: Kept {inlier_count} Inliers, Removed {outlier_count} Outliers.")

    # 7. Visualization Setup
    # Draw ALL matches (Raw SIFT) in red/chaotic colors to show the noise
    draw_params_raw = dict(matchColor=(0, 0, 255), # Red lines
                           singlePointColor=(0, 0, 255),
                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    img_raw_matches = cv2.drawMatches(img1_rgb, kp1, img2_rgb, kp2, good_matches, None, **draw_params_raw)

    # Draw ONLY RANSAC Inliers in clean green
    draw_params_ransac = dict(matchColor=(0, 255, 0), # Green lines
                              singlePointColor=(0, 255, 0),
                              matchesMask=matchesMask, # Only draw the 1s
                              flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    
    img_ransac_matches = cv2.drawMatches(img1_rgb, kp1, img2_rgb, kp2, good_matches, None, **draw_params_ransac)

    # 8. Create the Figure for the Presentation
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 10))
    fig.suptitle("Overcoming Perspective Distortion (The Facade Trap)", fontsize=18, fontweight='bold')

    axes[0].imshow(img_raw_matches)
    axes[0].set_title(f"Stage 1: Raw SIFT Matches ({len(good_matches)} points)\nNotice the false connections caused by the off-nadir building facades.", fontsize=14)
    axes[0].axis('off')

    axes[1].imshow(img_ransac_matches)
    axes[1].set_title(f"Stage 2: RANSAC Filtered Inliers ({inlier_count} points)\nThe mathematical consensus isolating true planar matches and rejecting vertical noise.", fontsize=14)
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Presentation visual generated successfully: {output_filename}")

if __name__ == '__main__':
    # Update these paths to point to one specific success case in your data/hong_kong!
    # Choose an image that clearly shows the side of a building.
    DRONE_IMAGE = 'data/hong_kong\images\drone perspective\langham place\langham place 1.png' 
    SATELLITE_IMAGE = 'data/hong_kong\images\satelite\langham place\langham place 3.png'
    
    generate_ransac_presentation_visual(DRONE_IMAGE, SATELLITE_IMAGE)