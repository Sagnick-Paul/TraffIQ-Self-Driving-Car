# 🚗 TraffIQ - Autonomous Vehicle AI  

## 📌 Overview  
TraffIQ is an autonomous driving system that uses deep learning models to control a vehicle in real-time using camera input. It combines **lane-following (end-to-end steering)** and **obstacle detection (YOLO)** to make intelligent driving decisions.

---

## 🧠 Features  
- 🚘 End-to-end lane detection using neural networks  
- 🚧 Real-time obstacle detection and avoidance (YOLO)  
- ⚡ Dynamic throttle and steering control  
- 🔁 Closed-loop control with simulator feedback  
- 🧩 Modular architecture (easy to extend)

---

## ⚙️ Tech Stack  
- Python  
- OpenCV  
- ONNX Runtime  
- TensorFlow / PyTorch (for training)  
- Socket.IO + Flask (real-time communication)  

---

## 🚀 How to Run  

```bash
pip install -r requirements.txt
python src/main.py
```

```mermaid
flowchart TD

%% ===========================
%% Main Pipeline
%% ===========================

A([Start Server]) --> B[Connect to Simulator]
B --> C[Receive Telemetry Data]

C --> D[Decode Base64 Image]
D --> E[Convert to NumPy Array]

%% ===========================
%% Steering Pipeline
%% ===========================

E --> F1[Steering Preprocess]
F1 --> F2[Crop → YUV → Gray → Resize]
F2 --> F3[[ONNX Steering Model]]
F3 --> F4[Steering Angle Output]

%% ===========================
%% YOLO Pipeline
%% ===========================

E --> G1[YOLO Preprocess]
G1 --> G2[Resize 640×640 + Normalize]
G2 --> G3[[YOLO ONNX Model]]
G3 --> G4[Detection Outputs]
G4 --> G5[Filter by Confidence]
G5 --> G6[Analyze Obstacles]
G6 --> G7[Obstacle Position + Area]

%% ===========================
%% Decision Layer
%% ===========================

F4 --> H{{Decision Layer}}
G7 --> H

H --> I[Adjust Steering]
H --> J[Compute Throttle]

I --> K[Clamp Steering]
J --> L[Speed Limiting + Clamp]

K --> M([Send Control])
L --> M

M --> N([Emit Steering + Throttle])

%% ===========================
%% Color Classes
%% ===========================

classDef input fill:#D6EAF8,stroke:#1F618D,stroke-width:2px,color:#000;
classDef preprocess fill:#D5F5E3,stroke:#239B56,stroke-width:2px,color:#000;
classDef steering fill:#FADBD8,stroke:#C0392B,stroke-width:2px,color:#000;
classDef yolo fill:#FCF3CF,stroke:#B7950B,stroke-width:2px,color:#000;
classDef decision fill:#E8DAEF,stroke:#7D3C98,stroke-width:3px,color:#000;
classDef output fill:#FDEDEC,stroke:#922B21,stroke-width:2px,color:#000;

%% ===========================
%% Assign Classes
%% ===========================

class A,B,C input;
class D,E,F1,F2,G1,G2 preprocess;
class F3,F4 steering;
class G3,G4,G5,G6,G7 yolo;
class H,I,J,K,L decision;
class M,N output;

%% ===========================
%% Link Styling
%% ===========================

linkStyle default stroke:#5D6D7E,stroke-width:2px
X --> C
```
