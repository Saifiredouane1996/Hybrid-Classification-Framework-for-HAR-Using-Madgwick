# Hybrid-Classification-Framework-for-HAR-Using-Madgwick
# 🧠 Lightweight Human Activity Recognition with Madgwick Fusion + HARLightNet

## 📌 Overview

This repository implements a complete pipeline for **Human Activity Recognition (HAR)** based on:

1. **Sensor-level fusion using Madgwick filter**
2. **Lightweight deep learning model (HARLightNet)**

The core idea is to improve recognition performance by transforming raw IMU signals into **physically meaningful representations** (orientation + global acceleration) before feeding them into a neural network.

---

## 🚀 Pipeline

```
Raw IMU Signals (Acc + Gyro + Mag)
            ↓
   Madgwick Sensor Fusion
            ↓
Orientation (Quaternion / Euler) + Global Acceleration
            ↓
      HARLightNet Model
            ↓
     Human Activity Recognition
```

---

## 📂 Project Structure

```
├── Madgwick_Fusion.py          # Sensor fusion using Madgwick filter
├── HARLightNet_Architecture.py # Deep learning model
└── README.md
```

---

## ⚙️ Step 1 — Madgwick Sensor Fusion

### 🔹 Purpose

Transform raw IMU signals into:

* Orientation (quaternions + Euler angles)
* Acceleration in the global reference frame

### 🔹 How to Use

1. **Define your dataset path**

In `Madgwick_Fusion.py`:

```python
input_folder = "path_to_input_data"
output_folder = "path_to_output_data"
```

2. **Adapt sensor configuration (IMPORTANT)**

Update `SENSOR_CONFIG` depending on your dataset:

```python
SENSOR_CONFIG = {
    "SensorName": {
        "acc": ["acc_x", "acc_y", "acc_z"],
        "gyro": ["gyro_x", "gyro_y", "gyro_z"],
        "mag": ["mag_x", "mag_y", "mag_z"]
    }
}
```

3. **Run the script**

```bash
python Madgwick_Fusion.py
```

### 🔹 Output

Each processed file will contain:

* Quaternion: `q0, q1, q2, q3`
* Euler angles: `roll, pitch, yaw`
* Global acceleration: `acc_global_X/Y/Z`

👉 These features are appended to the original dataset.

---

## 🧠 Step 2 — HARLightNet Model

### 🔹 Purpose

Perform activity classification using enriched features from Madgwick fusion.

---

### 🔹 Input Format

The model expects:

```python
x.shape = (B, C, T)
```

Where:

* `B`: batch size
* `C`: number of features (sensor channels)
* `T`: time window length
  
---

### 🔹 How to Use

#### 1. Import the model

```python
from HARLightNet_Architecture import HARLightNet
```

#### 2. Initialize the model

```python
model = HARLightNet(
    in_channels=NUM_FEATURES,
    num_classes=NUM_CLASSES
)
```

#### 3. Forward pass

```python
output = model(x)  # logits
```

#### 4. Extract features (optional)

```python
features = model(x, return_features=True)
```

---

## 🔗 Integrating Both Steps

### Full Workflow

1. Apply **Madgwick fusion** on raw dataset
2. Use generated features to create sliding windows
3. Feed windows into **HARLightNet**

---

## ⚠️ Notes

* Ensure correct **sampling frequency (`freq`)** in Madgwick
* Gyroscope units must be consistent (radians/sec recommended)
* Sliding window preprocessing is required before training

---

## 📚 Citation

If you use this work, please cite the associated paper (to be added):

```bibtex
@article{saifi2026hybrid,
  title={Hybrid classification framework for human activity recognition using madgwick sensor fusion and lightweight deep learning},
  author={Saifi, Redouane and Achroufene, Achour and Attoumi, Hocine and Souici, Lydia},
  journal={Computing},
  volume={108},
  number={4},
  pages={58},
  year={2026},
  publisher={Springer}
}
```

---

