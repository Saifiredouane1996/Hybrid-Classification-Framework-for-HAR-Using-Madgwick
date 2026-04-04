"""
Madgwick-based Sensor Fusion Pipeline
-------------------------------------

This module applies the Madgwick filter to IMU data (accelerometer, gyroscope,
and optionally magnetometer) to estimate orientation and transform acceleration
into the global reference frame.

The implementation is dataset-agnostic and can be reused with any dataset
by simply redefining the sensor column mappings.
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm, trange

from ahrs.filters import Madgwick
from ahrs.common.orientation import q2euler
from ahrs.common.quaternion import Quaternion


# ============================================================
# 1. SENSOR CONFIGURATION (DATASET-AGNOSTIC)
# ============================================================

"""
Define sensor configurations as a dictionary.

Each sensor must contain:
- 3 accelerometer columns
- 3 gyroscope columns
- 3 magnetometer columns (optional but recommended)

This structure makes the pipeline reusable for any dataset.
"""
SENSOR_CONFIG = {
    "Hand": {
        "acc": ["IMU_hand_acc_X", "IMU_hand_acc_Y", "IMU_hand_acc_Z"],
        "gyro": ["IMU_hand_gyro_X", "IMU_hand_gyro_Y", "IMU_hand_gyro_Z"],
        "mag": ["IMU_hand_mag_X", "IMU_hand_mag_Y", "IMU_hand_mag_Z"]
    },
    "Chest": {
        "acc": ["IMU_chest_acc_X", "IMU_chest_acc_Y", "IMU_chest_acc_Z"],
        "gyro": ["IMU_chest_gyro_X", "IMU_chest_gyro_Y", "IMU_chest_gyro_Z"],
        "mag": ["IMU_chest_mag_X", "IMU_chest_mag_Y", "IMU_chest_mag_Z"]
    },
    "Ankle": {
        "acc": ["IMU_ankle_acc_X", "IMU_ankle_acc_Y", "IMU_ankle_acc_Z"],
        "gyro": ["IMU_ankle_gyro_X", "IMU_ankle_gyro_Y", "IMU_ankle_gyro_Z"],
        "mag": ["IMU_ankle_mag_X", "IMU_ankle_mag_Y", "IMU_ankle_mag_Z"]
    }
}


# ============================================================
# 2. CORE TRANSFORMATIONS
# ============================================================

def quaternion_to_dataframe(Q, acc_global, euler_in_degrees=True):
    """
    Convert quaternion sequence and global acceleration into a structured DataFrame.

    Parameters
    ----------
    Q : ndarray (N,4)
        Quaternion sequence [w, x, y, z]
    acc_global : ndarray (N,3)
        Acceleration expressed in the global frame
    euler_in_degrees : bool
        Convert Euler angles from radians to degrees

    Returns
    -------
    pd.DataFrame
        Contains quaternion, Euler angles, and global acceleration
    """

    # Convert quaternion to Euler angles (roll, pitch, yaw)
    eulers = np.array([q2euler(q) for q in Q])

    if euler_in_degrees:
        eulers = np.rad2deg(eulers)

    return pd.DataFrame({
        "q0": Q[:, 0],
        "q1": Q[:, 1],
        "q2": Q[:, 2],
        "q3": Q[:, 3],
        "roll": eulers[:, 0],
        "pitch": eulers[:, 1],
        "yaw": eulers[:, 2],
        "acc_global_X": acc_global[:, 0],
        "acc_global_Y": acc_global[:, 1],
        "acc_global_Z": acc_global[:, 2]
    })


def rotate_acceleration(Q, acc):
    """
    Rotate acceleration vectors from sensor frame to global frame using quaternions.

    Parameters
    ----------
    Q : ndarray (N,4)
        Quaternion sequence
    acc : ndarray (N,3)
        Acceleration in sensor frame

    Returns
    -------
    ndarray (N,3)
        Acceleration in global reference frame
    """

    acc_global = np.zeros_like(acc)

    for i, q in enumerate(Q):
        acc_global[i] = Quaternion(q).rotate(acc[i])

    return acc_global


# ============================================================
# 3. MADGWICK FILTER APPLICATION
# ============================================================

def apply_madgwick_filter(df, sensor_cfg, freq=100.0,
                          use_magnetometer=True,
                          gyro_in_degrees=False,
                          euler_in_degrees=True,
                          vectorized=True,
                          show_progress=False):
    """
    Apply Madgwick filter to a single sensor.

    This function estimates orientation and transforms acceleration
    into the global frame.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset
    sensor_cfg : dict
        Sensor configuration (acc, gyro, mag)
    freq : float
        Sampling frequency (Hz)
    use_magnetometer : bool
        Use MARG (Mag+Acc+Gyro) or IMU (Acc+Gyro only)
    gyro_in_degrees : bool
        Convert gyroscope data to radians if needed
    vectorized : bool
        Use fast batch computation or iterative mode

    Returns
    -------
    pd.DataFrame
        Processed features
    """

    # Extract sensor data
    acc = df[sensor_cfg["acc"]].to_numpy(dtype=float)
    gyr = df[sensor_cfg["gyro"]].to_numpy(dtype=float)
    mag = df[sensor_cfg["mag"]].to_numpy(dtype=float)

    # Convert gyro to radians if required
    if gyro_in_degrees:
        gyr = np.deg2rad(gyr)

    n = len(df)

    # --------------------------------------------------------
    # FAST VECTORIZED MODE (RECOMMENDED)
    # --------------------------------------------------------
    if vectorized:

        if use_magnetometer:
            madgwick = Madgwick(gyr=gyr, acc=acc, mag=mag,
                                frequency=freq, beta=0.5)
        else:
            madgwick = Madgwick(gyr=gyr, acc=acc,
                                frequency=freq, beta=0.5)

        Q = madgwick.Q  # Quaternion sequence

    # --------------------------------------------------------
    # ITERATIVE MODE (FOR DEBUGGING / ANALYSIS)
    # --------------------------------------------------------
    else:
        madgwick = Madgwick(frequency=freq)

        Q = np.zeros((n, 4))
        Q[0] = np.array([1., 0., 0., 0.])  # Identity quaternion

        iterator = trange(
            1, n, desc="Madgwick") if show_progress else range(1, n)

        for t in iterator:
            if use_magnetometer:
                Q[t] = madgwick.updateMARG(Q[t-1], gyr[t], acc[t], mag[t])
            else:
                Q[t] = madgwick.updateIMU(Q[t-1], gyr[t], acc[t])

    # Rotate acceleration to global frame
    acc_global = rotate_acceleration(Q, acc)

    # Convert to structured DataFrame
    return quaternion_to_dataframe(Q, acc_global, euler_in_degrees)


# ============================================================
# 4. DATA PREPROCESSING (GENERIC)
# ============================================================

def preprocess_dataframe(df, drop_columns=None, label_column=None):
    """
    Generic preprocessing pipeline.

    - Remove unwanted columns
    - Remove invalid labels
    - Fill missing values

    This function can be adapted for any dataset.
    """

    if drop_columns:
        df = df.drop(columns=drop_columns, errors='ignore')

    if label_column:
        df = df[df[label_column] != 0].reset_index(drop=True)

    # Fill missing values with column mean
    df = df.fillna(df.mean(numeric_only=True))

    return df


# ============================================================
# 5. FULL PIPELINE
# ============================================================

def process_dataset(input_path, output_path,
                    sensor_config,
                    freq=100.0):
    """
    Full pipeline:
    - Load dataset
    - Preprocess
    - Apply Madgwick on each sensor
    - Save enriched dataset
    """

    df = pd.read_csv(input_path)

    # Preprocessing (customize if needed)
    df = preprocess_dataframe(df)

    results = []

    for sensor_name, cfg in sensor_config.items():

        sensor_features = apply_madgwick_filter(
            df,
            cfg,
            freq=freq,
            vectorized=True
        )

        # Add prefix to identify sensor origin
        sensor_features = sensor_features.add_prefix(f"{sensor_name}_")

        results.append(sensor_features)

    # Concatenate all features
    df_final = pd.concat([df] + results, axis=1)

    # Save result
    df_final.to_csv(output_path, index=False)


# ============================================================
# 6. EXAMPLE USAGE
# ============================================================

if __name__ == "__main__":

    input_folder = "path_to_input_data"
    output_folder = "path_to_output_data"

    os.makedirs(output_folder, exist_ok=True)

    for subject_id in tqdm(range(1, 10), desc="Processing subjects"):

        input_file = os.path.join(input_folder, f"subject{subject_id}.csv")
        output_file = os.path.join(
            output_folder, f"processed_subject{subject_id}.csv")

        process_dataset(
            input_file,
            output_file,
            SENSOR_CONFIG,
            freq=100.0
        )
