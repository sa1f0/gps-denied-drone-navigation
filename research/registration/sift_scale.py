import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import math

def generate_qualitative_side_by_side(drone_img_path, sat_img_path, altitude_m=15.0, fov_deg=90.0, output_filename="output/qualitative_side_by_side.png"):
    print("Executing Pipeline for Qualitative Visual...")
    
    # 1. Load Images
    img_drone = cv2.imread(drone_img_path)
    img_sat = cv2.imread(sat_img_path)
    
    if img_drone is None or img_sat is None:
        print("Error: Could not load images. Check paths.")
        return

    img_drone_rgb = cv2.cvtColor(img_drone, cv2.COLOR_BGR2RGB)
    img_sat_rgb = cv2.cvtColor(img_sat, cv2.COLOR_BGR2RGB)
    
    h_drone, w_drone, _ = img_drone.shape
    h_sat, w_sat, _ = img_sat.shape

    # 2. SIFT + RANSAC
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(cv2.cvtColor(img_drone, cv2.COLOR_BGR2GRAY), None)
    kp2, des2 = sift.detectAndCompute(cv2.cvtColor(img_sat, cv2.COLOR_BGR2GRAY), None)

    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))
    matches = flann.knnMatch(des1, des2, k=2)

    good_matches = [m for m, n in matches if m.distance < 0.80 * n.distance]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    
    if H is None:
        print("Error: Not enough good matches to compute Homography.")
        return

    # 3. Geometric Projection
    corners_drone = np.float32([[0, 0], [0, h_drone-1], [w_drone-1, h_drone-1], [w_drone-1, 0]]).reshape(-1, 1, 2)
    center_drone = np.float32([[[w_drone / 2.0, h_drone / 2.0]]])

    projected_corners = cv2.perspectiveTransform(corners_drone, H)
    projected_center = cv2.perspectiveTransform(center_drone, H)
    
    P_projected_x = projected_center[0][0][0]
    P_projected_y = projected_center[0][0][1]

    cx_sat, cy_sat = w_sat / 2.0, h_sat / 2.0
    delta_x = P_projected_x - cx_sat
    delta_y = P_projected_y - cy_sat
    
    fov_rad = math.radians(fov_deg)
    gsd = (2 * altitude_m * math.tan(fov_rad / 2)) / w_drone
    offset_x = delta_x * gsd
    offset_y = delta_y * gsd

    # 4. Visualization Generation (Side-by-Side)
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(16, 8))
    fig.suptitle("Qualitative Analysis: Raw Input vs. Projected Telemetry", fontsize=18, fontweight='bold', y=0.98)

    # --- LEFT PANEL: Drone View ---
    ax_left = axes[0]
    ax_left.imshow(img_drone_rgb)
    ax_left.axis('off')
    ax_left.set_title("UAV Camera Input", fontsize=15, pad=15)
    
    # Draw crosshair in the center of the drone view
    ax_left.plot(w_drone/2, h_drone/2, marker='+', color='cyan', markersize=20, markeredgewidth=2)

    # --- RIGHT PANEL: Satellite Projection ---
    ax_right = axes[1]
    
    # Draw the projected polygon
    polygon = np.int32(projected_corners)
    cv2.polylines(img_sat_rgb, [polygon], isClosed=True, color=(0, 255, 255), thickness=4)
    ax_right.imshow(img_sat_rgb)
    ax_right.axis('off')
    ax_right.set_title("Orthorectified Satellite Map via RANSAC", fontsize=15, pad=15)

    # Plot Map Center
    ax_right.plot(cx_sat, cy_sat, marker='P', color='red', markersize=15, markeredgewidth=2)
    
    # Plot Projected Drone Center
    ax_right.plot(P_projected_x, P_projected_y, marker='o', color='cyan', markersize=10, markeredgewidth=2, markeredgecolor='black')
    
    ax_right.text(P_projected_x, P_projected_y + 30, "Projected Offset", color='cyan', fontsize=12, fontweight='bold', ha='center',
            path_effects=[patheffects.withStroke(linewidth=3, foreground='black')])

    # Draw line connecting centers
    ax_right.plot([cx_sat, P_projected_x], [cy_sat, P_projected_y], color='yellow', linestyle='--', linewidth=2)

    # Add Telemetry Text Box overlay on the right panel
    dashboard_text = (
        f"Inliers: {np.sum(mask)}\n"
        f"GSD: {gsd:.4f} m/px\n"
        f"ΔX: {offset_x:.2f}m\n"
        f"ΔY: {offset_y:.2f}m"
    )
    ax_right.text(0.02, 0.02, dashboard_text, transform=ax_right.transAxes, fontsize=12, family='monospace',
            verticalalignment='bottom', bbox=dict(facecolor='black', alpha=0.8, edgecolor='cyan', lw=2), color='lime')

    plt.tight_layout()
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Final presentation visual saved: {output_filename}")

if __name__ == '__main__':
    # Using your validated Kowloon Park paths
    DRONE_IMAGE = 'data/hong_kong/images/drone perspective/kowloon park/kowloon park3.png' 
    SATELLITE_IMAGE = 'data/hong_kong/images/satelite/kowloon park/kowloon park 1.png'
    
    generate_qualitative_side_by_side(DRONE_IMAGE, SATELLITE_IMAGE, altitude_m=25.0, fov_deg=90.0)