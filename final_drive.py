import eventlet
eventlet.monkey_patch()

import socketio
import numpy as np
from flask import Flask
import base64
from io import BytesIO
from PIL import Image
import cv2
import onnxruntime as ort
import traceback

# ================= CONFIG =================
sio = socketio.Server(async_mode='eventlet', cors_allowed_origins='*')
app = Flask(__name__)

speed_limit = 1

# Load models
steering_session = ort.InferenceSession("final model/model_v3.onnx", providers=['CPUExecutionProvider'])
yolo_session = ort.InferenceSession("final model/best_obstacle_detection.onnx", providers=['CPUExecutionProvider'])

# ==========================================

# ---------- STEERING PREPROCESS ----------
# 
def steering_preprocess(img):
    """
    Standard preprocessing for Udacity Simulator:
    - Crop sky (60 pixels) and hood (25 pixels from bottom)
    - Resize to (200, 66) as per Nvidia model architecture
    - Normalize pixel values
    """
    # Crop height to 60:135 (Total original height 160)
    img = img[60:135, :, :]
    
    # Convert to YUV color space (standard for Nvidia model architecture)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    
    # Resize to model input size
    img = cv2.resize(img, (200, 66))
    
    # Normalize
    img = img / 255.0
    
    # Convert HWC to CHW (standard for PyTorch/ONNX models)
    img = np.transpose(img, (2, 0, 1))
    
    # Add batch dimension (1, C, H, W)
    img = np.expand_dims(img, axis=0)
    
    return img.astype(np.float32)
# 
# 
# 
# def steering_preprocess(img):
#     img = img[60:135, :, :]
    
#     yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
#     yuv = cv2.resize(yuv, (200, 66))
#     yuv = yuv / 255.0

#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
#     gray = cv2.resize(gray, (200, 66))
#     gray = gray / 255.0
#     gray = np.expand_dims(gray, axis=-1)

#     img_4ch = np.concatenate((yuv, gray), axis=2)

#     img_4ch = np.transpose(img_4ch, (2, 0, 1))
#     img_4ch = np.expand_dims(img_4ch, axis=0)

#     return img_4ch.astype(np.float32)

# ---------- YOLO PREPROCESS ----------
def yolo_preprocess(img):
    img_resized = cv2.resize(img, (416, 416))
    img_resized = img_resized / 255.0
    img_resized = np.transpose(img_resized, (2, 0, 1))
    img_resized = np.expand_dims(img_resized, axis=0)
    return img_resized.astype(np.float32)

# ---------- YOLO POSTPROCESS ----------
def get_obstacles(outputs, conf_threshold=0.5):
    # Output shape is (1, 15, 3549) -> detections = (15, 3549)
    detections = outputs[0][0]
    
    # Transpose to (3549, 15)
    detections = detections.T
    
    obstacles = []

    for row in detections:
        # Indices 0-3 are cx, cy, w, h. Indices 4-14 are class scores.
        classes_scores = row[4:]
        conf = np.max(classes_scores)
        
        if conf > conf_threshold:
            cls = np.argmax(classes_scores)
            cx, cy, w, h = row[:4]
            
            # Convert cx, cy, w, h to x1, y1, x2, y2
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
            
            obstacles.append((x1, y1, x2, y2, conf, cls))
    
    # Simple NMS-like filter: sort by confidence and take top detections
    obstacles.sort(key=lambda x: x[4], reverse=True)
    return obstacles[:10]  # Limit to top 10 detections for performance

def analyze_obstacles(obstacles, img_width=416):
    obstacle_ahead = False
    obstacle_left = False
    obstacle_right = False
    max_area = 0

    for (x1, y1, x2, y2, conf, cls) in obstacles:
        area = (x2 - x1) * (y2 - y1)
        center_x = (x1 + x2) / 2

        if area > max_area:
            max_area = area
            obstacle_ahead = True

            if center_x < img_width / 3:
                obstacle_left = True
            elif center_x > 2 * img_width / 3:
                obstacle_right = True

    return obstacle_ahead, obstacle_left, obstacle_right, max_area

# ---------- DECISION LAYER ----------
def compute_control(speed, steering_angle, obstacle_data):
    obstacle_ahead, obstacle_left, obstacle_right, area = obstacle_data

    # Steering factor: slow down in sharp turns
    turn_factor = 1.0 - abs(steering_angle) * 0.5   # Adjust sensitivity

    # Speed error factor
    speed_error_factor = 1.0 - (speed / speed_limit)
    speed_error_factor = max(0.0, speed_error_factor)  # Don't go negative

    # Obstacle danger factor
    danger_factor = 1.0
    if obstacle_ahead:
        danger = min(area / 50000, 1.0)
        danger_factor = 1.0 - danger

        # Steering adjustment
        if obstacle_left:
            steering_angle += 0.15
        elif obstacle_right:
            steering_angle -= 0.15

    # Combine factors multiplicatively
    throttle = turn_factor * speed_error_factor * danger_factor

    # Clamp and ensure minimum
    throttle = max(0.1, min(0.5, throttle))
    steering_angle = max(-1.0, min(1.0, steering_angle))

    return steering_angle, throttle

# ==========================================

# @sio.on('telemetry')
# def telemetry(sid, data):
#     if not data:
#         # Some simulators send an initial empty message
#         sio.emit('manual', data={}, skip_sid=True)
#         return
    
#     print("DEBUG: Telemetry received!")
#     try:
#         speed = float(data['speed'])
#         image_data = data['image']
        
#         # Decode image
#         image = Image.open(BytesIO(base64.b64decode(image_data)))
#         image = np.asarray(image)

#         # ===== STEERING MODEL =====
#         steering_input = steering_preprocess(image)
#         steering_output = steering_session.run(
#             None, {steering_session.get_inputs()[0].name: steering_input}
#         )
#         steering_angle = float(steering_output[0].flatten()[0])

#         # ===== YOLO MODEL =====
#         yolo_input = yolo_preprocess(image)
#         yolo_output = yolo_session.run(
#             None, {yolo_session.get_inputs()[0].name: yolo_input}
#         )

#         obstacles = get_obstacles(yolo_output)
#         obstacle_data = analyze_obstacles(obstacles)

#         # ===== DECISION =====
#         steering_angle, throttle = compute_control(
#             speed, steering_angle, obstacle_data
#         )

#         # Log for debugging - this confirms commands are being sent
#         print(f"CONTROL: Steer={steering_angle:.3f} | Throttle={throttle:.3f} | Speed={speed:.2f} | Obstacles={len(obstacles)}")

#         send_control(steering_angle, throttle)

#     except Exception as e:
#         print(f"ERROR in telemetry loop: {e}")
#         traceback.print_exc()

@sio.on('telemetry')
def telemetry(sid, data):
    if not data:
        sio.emit('manual', data={}, skip_sid=True)
        return
    
    print("DEBUG: Telemetry received!")
    try:
        speed = float(data['speed'])
        image_data = data['image']
        
        # Decode image
        image = Image.open(BytesIO(base64.b64decode(image_data)))
        image = np.asarray(image)

        # ===== STEERING MODEL =====
        steering_input = steering_preprocess(image)
        steering_output = steering_session.run(
            None, {steering_session.get_inputs()[0].name: steering_input}
        )
        steering_angle = float(steering_output[0].flatten()[0])

        # ===== YOLO MODEL - DISABLED FOR TESTING =====
        # yolo_input = yolo_preprocess(image)
        # yolo_output = yolo_session.run(
        #     None, {yolo_session.get_inputs()[0].name: yolo_input}
        # )
        # obstacles = get_obstacles(yolo_output)
        # obstacle_data = analyze_obstacles(obstacles)
        
        # Fake "no obstacle" data
        obstacles = []
        obstacle_data = (False, False, False, 0)  # No obstacles

        # ===== SIMPLE THROTTLE (from working code) =====
        throttle = 1.0 - speed / speed_limit
        throttle = max(0.1, min(1.0, throttle))

        print(f"PURE LANE FOLLOW: Steer={steering_angle:.3f} | Throttle={throttle:.3f} | Speed={speed:.2f}")

        send_control(steering_angle, throttle)

    except Exception as e:
        print(f"ERROR in telemetry loop: {e}")
        traceback.print_exc()

@sio.on('connect')
def connect(sid, environ):
    print(f"CONNECTED: Simulator joined with SID {sid}")
    print(f"DEBUG: Client transport: {environ.get('wsgi.url_scheme')} | {environ.get('HTTP_CONNECTION')}")
    send_control(0, 0)

@sio.on('disconnect')
def disconnect(sid):
    print(f"DISCONNECTED: Client {sid} left")

def send_control(steering_angle, throttle):
    sio.emit('steer', data={
        'steering_angle': str(float(steering_angle)),
        'throttle': str(float(throttle)),
        'brake': '0.0'
    }, skip_sid=True)

# ================= MAIN =================
if __name__ == '__main__':
    print("Starting Autonomous Driving Server...")
    app = socketio.Middleware(sio, app)
    eventlet.wsgi.server(eventlet.listen(('', 4567)), app)