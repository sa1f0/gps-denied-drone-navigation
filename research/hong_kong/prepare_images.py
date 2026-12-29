import os
import re
from PIL import Image

def dms_to_decimal(dms_str):
    """Converts a string like 22°17'58.36"N to a decimal float."""
    # Find all numbers in the string
    parts = re.findall(r"[\d\.]+", dms_str)
    if len(parts) < 3:
        return 0.0
    degrees = float(parts[0])
    minutes = float(parts[1])
    seconds = float(parts[2])
    
    decimal = degrees + (minutes / 60) + (seconds / 3600)
    
    # Handle South and West
    if 'S' in dms_str or 'W' in dms_str:
        decimal *= -1
        
    return round(decimal, 6)

def crop_to_square(image_path):
    """Opens an image, crops it to the center square, and saves it."""
    try:
        img = Image.open(image_path)
        width, height = img.size
        
        if width == height:
            return # Already square
            
        # Calculate the crop box for the center square
        new_size = min(width, height)
        left = (width - new_size) / 2
        top = (height - new_size) / 2
        right = (width + new_size) / 2
        bottom = (height + new_size) / 2
        
        img_cropped = img.crop((left, top, right, bottom))
        img_cropped.save(image_path)
        print(f"Cropped to square: {os.path.basename(image_path)}")
    except Exception as e:
        print(f"Error cropping {image_path}: {e}")

def process_dataset(base_dir):
    drone_dir = os.path.join(base_dir, 'images', 'drone perspective')
    sat_dir = os.path.join(base_dir, 'images', 'satelite')
    coords_file = os.path.join(base_dir, 'coordinates.txt')
    
    print("--- STEP 1: CROPPING IMAGES TO SQUARE ---")
    # Process Drone images
    if os.path.exists(drone_dir):
        for location_folder in os.listdir(drone_dir):
            folder_path = os.path.join(drone_dir, location_folder)
            if os.path.isdir(folder_path):
                for img_name in os.listdir(folder_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        crop_to_square(os.path.join(folder_path, img_name))
                        
    # Process Satellite images
    if os.path.exists(sat_dir):
        for location_folder in os.listdir(sat_dir):
            folder_path = os.path.join(sat_dir, location_folder)
            if os.path.isdir(folder_path):
                for img_name in os.listdir(folder_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        crop_to_square(os.path.join(folder_path, img_name))
                        
    print("\n--- STEP 2: VALIDATING FOLDER STRUCTURE ---")
    drone_folders = set(os.listdir(drone_dir)) if os.path.exists(drone_dir) else set()
    sat_folders = set(os.listdir(sat_dir)) if os.path.exists(sat_dir) else set()
    
    missing_in_sat = drone_folders - sat_folders
    missing_in_drone = sat_folders - drone_folders
    
    if missing_in_sat:
        print(f"⚠️ ERROR: You are missing satellite folders for: {missing_in_sat}")
    if missing_in_drone:
        print(f"⚠️ ERROR: You are missing drone folders for: {missing_in_drone}")
    if not missing_in_sat and not missing_in_drone:
        print("✅ Folder structures match perfectly.")

    print("\n--- STEP 3: CONVERTING GPS COORDINATES ---")
    if os.path.exists(coords_file):
        converted_data = []
        with open(coords_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split(',')
                if len(parts) >= 3:
                    loc_id = parts[0].strip()
                    lat_str = parts[1].strip()
                    lon_str = parts[2].strip()
                    
                    lat_dec = dms_to_decimal(lat_str)
                    lon_dec = dms_to_decimal(lon_str)
                    
                    converted_data.append(f"{loc_id}, {lat_dec}, {lon_dec}\n")
                    print(f"Converted {loc_id}: {lat_str}, {lon_str} -> {lat_dec}, {lon_dec}")
                    
        # Write back the converted coordinates
        with open(coords_file, 'w') as f:
            f.writelines(converted_data)
        print("✅ coordinates.txt updated with Decimal Degrees.")
    else:
        print("⚠️ coordinates.txt not found.")

if __name__ == '__main__':
    # Assuming this script is run from inside the 'data/hong_kong' folder
    current_directory = os.getcwd()
    process_dataset(current_directory)