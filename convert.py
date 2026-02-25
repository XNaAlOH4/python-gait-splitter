import pandas as pd
import numpy as np
from scipy.signal import find_peaks
from scipy.interpolate import interp1d

CSV_FILE = "gait2.csv"
ANKLE_COL = "Right Ankle Dorsiflexion-Plantarflexion Angle (deg)"
HIP_COL = "Right Hip Flexion-Extension Angle (deg)"
KNEE_COL = "Right Knee Flexion-Extension Angle (deg)"
TOE_COL = "RTOEy (Noise Corrected)"

MIN_GAIT_TIME = 0.8
NORM_POINTS = 101

OUTPUT_FILE = "normGait.csv"

df = pd.read_csv(CSV_FILE)
FS = 1/df["Time (s)"].values[1]

ankle = df[ANKLE_COL].values
hip = df[HIP_COL].values
knee = df[KNEE_COL].values
toe_y = df[TOE_COL].values

time = np.arange(len(toe_y)) / FS

min_distance = int(MIN_GAIT_TIME * FS)

heel_indices, _ = find_peaks(
    -toe_y,
    distance=min_distance
)

heel_times = heel_indices / FS
def normalise(dat, ndx):
    gait_cycles = []

    for i in range(len(heel_indices) - 1):
        start = heel_indices[i]
        end = heel_indices[i + 1]

        if end - start < min_distance:
            continue

        cycle_signal = dat[start:end]
        cycle_time = time[start:end]

        # Normalize time to 0–100%
        norm_time = np.linspace(cycle_time[0], cycle_time[-1], NORM_POINTS)

        interp_func = interp1d(
            cycle_time,
            cycle_signal,
            kind="linear",
            fill_value="extrapolate"
        )

        gait_cycles.append(interp_func(norm_time))
    return np.array(gait_cycles).T

hip_cycles = normalise(hip, heel_indices)
knee_cycles = normalise(knee, heel_indices)
ankle_cycles = normalise(ankle, heel_indices)

gait_percent = np.linspace(0, 100, NORM_POINTS)

out_df = pd.DataFrame({"Gait_%": gait_percent})

for i in range(hip_cycles.shape[1]):
    out_df[f"Hip_C{i+1}"] = hip_cycles[:, i]

for i in range(knee_cycles.shape[1]):
    out_df[f"Knee_C{i+1}"] = knee_cycles[:, i]

for i in range(ankle_cycles.shape[1]):
    out_df[f"Ankle_C{i+1}"] = ankle_cycles[:, i]

out_df.to_csv(OUTPUT_FILE, index=False)

#print(f"Saved {gait_cycles.shape[1]} gait cycles to {OUTPUT_FILE}")
