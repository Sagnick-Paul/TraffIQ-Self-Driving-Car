#CORRECT CODE FOR ONNX

from turtle import speed

import socketio
import eventlet
import numpy as np
from flask import Flask
import base64
from io import BytesIO
from PIL import Image
import cv2
import onnxruntime as ort

# Configuration
sio = socketio.Server()
app = Flask(__name__)
speed_limit = 5

def img_preprocess(img):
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
    
    return img.astype(np.float32)


# def img_preprocess(img):
#     img = img[60:135, :, :]
    
#     # Convert to YUV
#     yuv = cv2.cvtColor(img, cv2.COLOR_RGB2YUV)
    
#     # Resize
#     yuv = cv2.resize(yuv, (200, 66))
    
#     # Normalize
#     yuv = yuv / 255.0

#     # Create 4th channel (example: grayscale or edges)
#     gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
#     gray = cv2.resize(gray, (200, 66))
#     gray = gray / 255.0
#     gray = np.expand_dims(gray, axis=-1)

#     # Concatenate → (66, 200, 4)
#     img_4ch = np.concatenate((yuv, gray), axis=2)

#     return img_4ch.astype(np.float32)



@sio.on('telemetry')
def telemetry(sid, data):
    if not data:
        return
    
    try:
        # Extract values from telemetry
        speed = float(data['speed'])
        image_data = data['image']
        
        # Decode base64 image string
        image = Image.open(BytesIO(base64.b64decode(image_data)))
        image = np.asarray(image)  # RGB format
        
        # Preprocess image
        processed_image = img_preprocess(image)
        # Convert HWC to CHW (PyTorch model expectation)
        processed_image = np.transpose(processed_image, (2, 0, 1))
        # Expand dimensions for model (Batch size 1, Channels, Height, Width)
        processed_image = np.expand_dims(processed_image, axis=0)
        
        # ONNX Inference
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: processed_image})
        
        # Extract steering angle
        steering_angle = float(outputs[0].flatten()[0])
        
        # Simple throttle logic based on speed limit
        # target_speed = 10 * (1 - abs(steering_angle)**0.5)

        # # Control throttle
        # if speed > target_speed:
        #     throttle = 0.0
        # else:
        #     throttle = 1.0
        throttle = 1.0 - speed / speed_limit
        
        # Clamp throttle between 0.1 and 1.0 to keep moving
        throttle = max(0.1, min(1.0, throttle))
        
        # Log to console for debugging
        print(f"TELEMETRY: Steering={steering_angle:.4f}, Throttle={throttle:.4f}, Speed={speed:.4f}")
        
        # Send control back to simulator
        send_control(steering_angle, throttle)
        
    except Exception as e:
        print(f"Error in telemetry: {e}")

@sio.on('connect')
def connect(sid, environ):
    print("Simulator connected!")
    send_control(0, 0)

def send_control(steering_angle, throttle):
    """
    Emits the 'steer' event to the simulator.
    Explicitly includes 'brake' set to '0' to avoid stalling.
    """
    sio.emit('steer', data={
        'steering_angle': str(float(steering_angle)),
        'throttle': str(float(throttle)),
        'brake': '0.0'
    }, skip_sid=True)

if __name__ == '__main__':
    # Path to the ONNX model entry point
    # Use 'model.onnx'. The '.data' file contains model weights and is loaded automatically.
    model_path = 'final model/model_v3.onnx'
    
    try:
        print(f"Loading ONNX model from {model_path}...")
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        print("Model loaded successfully!")
        
        # Start server
        app = socketio.Middleware(sio, app)
        print("Starting server on port 4567. Open the simulator and select Autonomous Mode.")
        eventlet.wsgi.server(eventlet.listen(('', 4567)), app)
        
    except Exception as e:
        print(f"--- FAILED TO START SERVER ---")
        print(f"Details: {e}")


#run this command  : .\venv\Scripts\python.exe drive.py

