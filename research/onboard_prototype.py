import asyncio
import time
import cv2
import numpy as np
import onnxruntime as ort
import faiss
import math

from mavsdk import System
from mavsdk.offboard import PositionNedYaw, OffboardError

# --- GLOBAL VARIABLES ---
target_x = 0.0
target_y = 0.0
target_z = -5.0  # Cruising altitude (NED coordinates, Z is negative)
current_altitude = 5.0 # Updated dynamically by telemetry
drone_fov_rad = math.radians(62.2) # Update with your Pi Camera's actual horizontal FOV!

# --- LOAD AI ASSETS ---
print("Loading ONNX Brain and FAISS Database...")
onnx_path = 'drone_brain_optimized.onnx'
ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])

# Dummy FAISS index (Replace with your actual precomputed satellite index)
embed_dim = 512
faiss_index = faiss.IndexFlatIP(embed_dim)
# faiss_index.add(np.load('satellite_embeddings.npy')) 

# Pre-load your satellite tiles into a dictionary or array so you can fetch them by ID
# satellite_tiles = np.load('satellite_images.npy') 

sift = cv2.SIFT_create()

# FLANN Matcher parameters (Lowe's Ratio Test)
FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)
flann = cv2.FlannBasedMatcher(index_params, search_params)

async def telemetry_tracker(drone):
    """Continuously updates the drone's real-time altitude for the GSD calculation."""
    global current_altitude
    async for position in drone.telemetry.position():
        current_altitude = position.relative_altitude_m
        await asyncio.sleep(0.5)

async def ai_pipeline_loop():
    """
    Phase 1, 2, and 3: The Brain.
    Runs continuously. If it drops frames or takes 300ms, the flight controller doesn't care.
    """
    global target_x, target_y, current_altitude
    
    # Initialize Camera (0 is usually the default USB/Pi camera)
    cap = cv2.VideoCapture(0)
    
    # Wait for the drone to reach an altitude where images make sense
    while current_altitude < 2.0:
        await asyncio.sleep(1)
        
    print("[AI] Visual Odometry Pipeline is LIVE.")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[AI] Camera frame dropped!")
            await asyncio.sleep(0.1)
            continue
            
        drone_h, drone_w = frame.shape[:2]

        # ==========================================
        # PHASE 1: MACRO-LEVEL SEMANTIC RETRIEVAL
        # ==========================================
        resized = cv2.resize(frame, (256, 256))
        img_data = resized.astype(np.float32) / 255.0
        img_data = np.transpose(img_data, (2, 0, 1)) # HWC to CHW
        img_data = np.expand_dims(img_data, axis=0)  # Batch dimension

        # Get 512-dim embedding from ResNet-50
        ort_inputs = {ort_session.get_inputs()[0].name: img_data}
        embedding = ort_session.run(None, ort_inputs)[0]
        
        # FAISS search for Top-1 Satellite Tile
        # D, I = faiss_index.search(embedding, 1)
        # best_match_id = I[0][0]
        # sat_img = satellite_tiles[best_match_id]
        
        # --- PLACEHOLDER FOR SITL ---
        sat_img = cv2.imread('dummy_satellite_tile.jpg') 
        if sat_img is None: sat_img = frame.copy() # Fallback if file missing
        sat_h, sat_w = sat_img.shape[:2]

        # ==========================================
        # PHASE 2: FINE GEOMETRIC REGISTRATION
        # ==========================================
        # Resize drone frame to match satellite height to prevent OpenCV drawing glitches
        scale_factor = sat_h / drone_h
        resized_drone = cv2.resize(frame, (int(drone_w * scale_factor), sat_h))

        kp_drone, des_drone = sift.detectAndCompute(resized_drone, None)
        kp_sat, des_sat = sift.detectAndCompute(sat_img, None)

        if des_drone is not None and des_sat is not None and len(des_drone) > 2 and len(des_sat) > 2:
            matches = flann.knnMatch(des_drone, des_sat, k=2)
            
            # Lowe's Ratio Test (0.80) to discard repeating building facades
            good_matches = []
            for m, n in matches:
                if m.distance < 0.80 * n.distance:
                    good_matches.append(m)

            # RANSAC Homography Solver (Needs at least 4 points, but we demand 15 for safety)
            if len(good_matches) > 15:
                src_pts = np.float32([kp_drone[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
                dst_pts = np.float32([kp_sat[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

                # Cap iterations at 2000 so the Pi 5 doesn't stall
                H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0, maxIters=2000)

                if H is not None:
                    # ==========================================
                    # PHASE 3: METRIC TRANSLATION (Dynamic GSD)
                    # ==========================================
                    # 1. Project the absolute center of the drone camera
                    drone_center = np.float32([[[resized_drone.shape[1]/2, resized_drone.shape[0]/2]]])
                    projected_center = cv2.perspectiveTransform(drone_center, H)
                    
                    # 2. Pixel Delta (Distance from Drone Center to Map Center)
                    px_delta_x = projected_center[0][0][0] - (sat_w / 2)
                    px_delta_y = projected_center[0][0][1] - (sat_h / 2)

                    # 3. Dynamic Ground Sample Distance (Meters per pixel)
                    # GSD = (2 * Z * tan(FOV/2)) / ImageWidth
                    gsd = (2 * current_altitude * math.tan(drone_fov_rad / 2)) / sat_w
                    
                    # 4. Final Metric Offset
                    # Note: Depending on map orientation, you may need to invert X or Y signs
                    metric_delta_x = px_delta_x * gsd
                    metric_delta_y = px_delta_y * gsd
                    
                    target_x = metric_delta_x
                    target_y = metric_delta_y
                    
                    print(f"[AI] LOCK! Inliers: {np.sum(mask)}/{len(good_matches)}. Offset -> X: {target_x:.2f}m, Y: {target_y:.2f}m")
            else:
                print(f"[AI] AMBIGUOUS. Only {len(good_matches)} valid features. Trusting IMU.")
        
        # Give CPU a breather
        await asyncio.sleep(0.01)

async def offboard_setpoint_pumper(drone):
    """
    The Muscle. Constantly streams setpoints at 10 Hz.
    Satisfies PX4's strict >2 Hz timeout rule.
    """
    global target_x, target_y, target_z
    print("[FLIGHT] Setpoint Pumper Active (10 Hz).")
    
    while True:
        try:
            # North/East/Down. We feed it the variables calculated by the AI!
            await drone.offboard.set_position_ned(
                PositionNedYaw(target_x, target_y, target_z, 0.0)
            )
        except Exception:
            pass
        await asyncio.sleep(0.1) # 10 Hz

async def run():
    global target_z
    drone = System()
    
    # 1. CONNECT
    await drone.connect(system_address="udpin://0.0.0.0:14540")
    print("Waiting for drone to connect...")
    async for state in drone.core.connection_state():
        if state.is_connected: break

    # Start tracking altitude in the background
    asyncio.ensure_future(telemetry_tracker(drone))

    print("Waiting for Global Position Lock...")
    async for health in drone.telemetry.health():
        if health.is_global_position_ok and health.is_home_position_ok: break

    # 2. ARM & TAKEOFF
    print("Arming motors...")
    await drone.action.arm()
    await drone.offboard.set_position_ned(PositionNedYaw(0.0, 0.0, 0.0, 0.0))

    print("Starting Offboard Mode...")
    try:
        await drone.offboard.start()
    except OffboardError as error:
        print(f"Offboard rejected: {error}")
        return

    # 3. SPIN UP CONCURRENT LOOPS
    # Start feeding PX4 its minimum heartbeat
    asyncio.ensure_future(offboard_setpoint_pumper(drone))
    
    # Wait for the drone to lift off to our 5m target altitude before starting the camera
    await asyncio.sleep(6) 
    
    # Fire up the massive AI computation engine in parallel
    ai_task = asyncio.ensure_future(ai_pipeline_loop())
    
    # Let the drone fly autonomously for 60 seconds based purely on AI calculations
    await asyncio.sleep(60)
    
    # 4. SHUTDOWN
    print("Mission complete. Landing...")
    ai_task.cancel() 
    target_x, target_y = 0.0, 0.0 # Command drone back over center
    await asyncio.sleep(3)
    await drone.action.land()

if __name__ == "__main__":
    asyncio.run(run())