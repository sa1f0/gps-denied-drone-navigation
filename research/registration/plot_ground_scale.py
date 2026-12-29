import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math

def generate_gsd_presentation_visual(sat_img_path, output_filename="output/gsd_translation_slide.png"):
    print(f"Loading satellite map: {sat_img_path}")
    
    # 1. Load the Satellite Image
    img = cv2.imread(sat_img_path)
    if img is None:
        print("Error: Could not load the satellite image. Check the file path.")
        return
        
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    H, W, _ = img_rgb.shape
    
    # Map Coordinates
    cx, cy = W // 2, H // 2  # Absolute Center of Map
    
    # Simulated Pixel Delta (The output from Phase 2 Homography)
    # Let's assume the drone is located to the top-left of the center
    dx_pixel, dy_pixel = -300, -200 
    px, py = cx + dx_pixel, cy + dy_pixel # Projected Drone Center
    
    # Drone Camera Specs
    fov_degrees = 90
    image_width_px = 1920

    # 2. Setup the Figure for the Slide
    fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(14, 7))
    fig.suptitle("Phase III: Dynamic Metric Translation (GSD vs. Altitude)", fontsize=18, fontweight='bold', y=0.98)

    # Function to draw each scenario
    def draw_scenario(ax, altitude, title_prefix):
        ax.imshow(img_rgb)
        ax.axis('off')
        
        # Calculate dynamic GSD
        # GSD = (2 * Z * tan(FOV/2)) / W
        fov_rad = math.radians(fov_degrees)
        gsd = (2 * altitude * math.tan(fov_rad / 2)) / image_width_px
        
        # Calculate physical offset
        offset_x_meters = dx_pixel * gsd
        offset_y_meters = dy_pixel * gsd
        
        # Calculate a conceptual box representing the drone's visual footprint on the map
        # Higher altitude = larger footprint box
        footprint_scale = altitude * 15 
        
        # Draw the Drone Footprint Box
        rect = patches.Rectangle((px - footprint_scale/2, py - footprint_scale/2), 
                                 footprint_scale, footprint_scale, 
                                 linewidth=3, edgecolor='cyan', facecolor='cyan', alpha=0.3, linestyle='dashed')
        ax.add_patch(rect)
        
        # Draw Absolute Center (Red Crosshair)
        ax.plot(cx, cy, marker='+', color='red', markersize=20, markeredgewidth=3)
        ax.text(cx + 20, cy + 30, "Map Center\n(0m, 0m)", color='white', fontsize=10, fontweight='bold', 
                bbox=dict(facecolor='red', alpha=0.6, edgecolor='none', pad=2))
        
        # Draw Projected Drone Location (Cyan Dot)
        ax.plot(px, py, marker='o', color='cyan', markersize=10)
        
        # Draw Pixel Delta Arrow
        ax.annotate('', xy=(px, py), xytext=(cx, cy),
                    arrowprops=dict(facecolor='yellow', edgecolor='yellow', width=3, headwidth=12))
        
        # Add Math Text Panel
        math_text = (
            f"Z (Altitude): {altitude} m\n"
            f"FOV: {fov_degrees}° | Sensor: {image_width_px}px\n"
            f"--------------------------\n"
            f"GSD = {gsd:.4f} m/px\n\n"
            f"Pixel Δ: x={dx_pixel}, y={dy_pixel}\n"
            f"Physical Offset:\n"
            f"  X = {offset_x_meters:.2f} m\n"
            f"  Y = {offset_y_meters:.2f} m"
        )
        
        ax.text(0.03, 0.03, math_text, transform=ax.transAxes, fontsize=12, fontweight='bold',
                verticalalignment='bottom', bbox=dict(boxstyle='round,pad=0.5', facecolor='black', alpha=0.8, edgecolor='cyan', lw=2), color='white')
        
        ax.set_title(f"{title_prefix}: Z = {altitude}m", fontsize=15, pad=10)

    # 3. Render Scenario 1: Low Altitude (e.g., in a valley/wadi)
    draw_scenario(axes[0], altitude=10.0, title_prefix="Low Altitude Scenario")
    
    # 4. Render Scenario 2: High Altitude (e.g., over a jabal)
    draw_scenario(axes[1], altitude=30.0, title_prefix="High Altitude Scenario")

    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    
    # 5. Save the Output
    plt.savefig(output_filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Slide visual generated successfully: {output_filename}")

if __name__ == '__main__':
    # Use the Right-Click -> "Copy Relative Path" trick in VS Code for this!
    SATELLITE_IMAGE = 'data/hong_kong\images\satelite\langham place\langham place 3.png'
    
    generate_gsd_presentation_visual(SATELLITE_IMAGE)