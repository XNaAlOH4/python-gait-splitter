import pandas as pd
import numpy as np
from scipy.signal import find_peaks

CSV_FILE = "gait2.csv"
TOE_COL = "RTOEy (Noise Corrected)"

MIN_GAIT_TIME = 1

df = pd.read_csv(CSV_FILE)
FS = 1/df["Time (s)"].values[1]
toe_y = df[TOE_COL].values

time = np.arange(len(toe_y)) / FS

min_distance = int(MIN_GAIT_TIME * FS)

# finding local minimum
min_indices, _ = find_peaks(
    -toe_y,
    distance=min_distance
)

min_times = min_indices / FS

heel_strikes = min_times[::2]
toe_offs     = min_times[1::2]

n = min(len(heel_strikes) - 1, len(toe_offs))
heel_strikes = heel_strikes[:n+1]
toe_offs     = toe_offs[:n]

stride_times = heel_strikes[1:] - heel_strikes[:-1]
stance_times = toe_offs - heel_strikes[:-1]
swing_times  = heel_strikes[1:] - toe_offs

stance_percent = stance_times / stride_times * 100
swing_percent  = swing_times  / stride_times * 100

stance_swing_ratio = stance_times / swing_times

print(f"Mean stance time      : {np.mean(stance_times):.3f} s")
print(f"Mean swing time       : {np.mean(swing_times):.3f} s", end='\n\n')
print(f"Mean stance %         : {np.mean(stance_percent):.1f} %")
print(f"Mean swing %          : {np.mean(swing_percent):.1f} %")
print(f"Mean stance–swing ratio: {np.mean(stance_swing_ratio):.2f}")
