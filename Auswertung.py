from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import sounddevice as sd
import soundfile as sf

# Version 3 - 514 Channels
PATH_TO_V3 = Path.cwd() / "V3_514"

out_v3, fs = sf.read(PATH_TO_V3 / "out3.wav")
s_v3,   fs = sf.read(PATH_TO_V3 / "s.wav")
x_v3,   fs = sf.read(PATH_TO_V3 / "x.wav")
y_v3,   fs = sf.read(PATH_TO_V3 / "y.wav")

if len(s_v3) != len(out_v3):
    extra_zeros = len(s_v3) - len(out_v3)
    out_v3 = np.concatenate((out_v3, np.zeros(extra_zeros)))

res_v3 = s_v3 - out_v3

# print("Playing res_v3.wav...")
# sd.play(res_v3, fs)
# sd.wait()


# Version 4 - 257 Channels
PATH_TO_V4 = Path.cwd() / "V4_257"

out_v4, fs = sf.read(PATH_TO_V4 / "out257_4.wav")
s_v4,   fs = sf.read(PATH_TO_V4 / "s257_4.wav")
x_v4,   fs = sf.read(PATH_TO_V4 / "x257_4.wav")
y_v4,   fs = sf.read(PATH_TO_V4 / "y257_4.wav")

if len(s_v4) != len(out_v4):
    extra_zeros = len(s_v4) - len(out_v4)
    out_v4 = np.concatenate((out_v4, np.zeros(extra_zeros)))

res_v4 = s_v4 - out_v4

# print("Playing res_v4.wav...")
# sd.play(res_v4, fs)
# sd.wait()



if len(s_v4) != len(y_v4):
    extra_zeros = len(s_v4) - len(y_v4)
    y_v4 = np.concatenate((y_v4, np.zeros(extra_zeros)))

target = y_v4 - s_v4
# print("Playing target...")
# sd.play(target, fs)
# sd.wait()


fig, axes = plt.subplots(4, 2, figsize=(10, 10))  # Creating subplots

# Create time arrays for each signal
time_v3 = np.arange(len(out_v3)) / fs
time_v4 = np.arange(len(out_v4)) / fs
time_target = np.arange(len(target)) / fs

# Original Signal
axes[0, 0].plot(time_v3, x_v3, label='farend speech')
axes[0, 0].plot(time_v3, s_v3, label='nearend speech')
axes[0, 0].set_title('Original Signal')
axes[0, 0].legend()


# Version 3 Plots
axes[1, 0].plot(time_v3, y_v3, label='Original Signal (y_v3)')
axes[1, 0].plot(time_v3, out_v3, label='Echo Canceled (out_v3)')
axes[1, 0].set_title('Version 3: Original vs Echo Canceled')
axes[1, 0].legend()

axes[1, 1].plot(time_v3, y_v3, label='Nearend Microphone Signal (y_v3)')
axes[1, 1].plot(time_v3, res_v3, label='Residual Echo (res_v3)')
axes[1, 1].set_title('Version 3: Microphone vs Residual Echo')
axes[1, 1].legend()

# Version 4 Plots
axes[2, 0].plot(time_v4, y_v4, label='Original Signal (y_v4)')
axes[2, 0].plot(time_v4, out_v4, label='Echo Canceled (out_v4)')
axes[2, 0].set_title('Version 4: Original vs Echo Canceled')
axes[2, 0].legend()

axes[2, 1].plot(time_v4, y_v4, label='Nearend Microphone Signal (y_v4)')
axes[2, 1].plot(time_v4, res_v4, label='Residual Echo (res_v4)')
axes[2, 1].set_title('Version 4: Microphone vs Residual Echo')
axes[2, 1].legend()

# Target Plot
axes[3, 0].plot(time_target, target, label='Target')
axes[3, 0].set_title('Target Signal')
axes[3, 0].legend()

# Residual echos
axes[3, 1].plot(time_v3, res_v3, label='residual v3')
axes[3, 1].plot(time_v4, res_v4, label='residual v4')
axes[3, 1].set_title('Residual signal (error)')
axes[3, 1].legend()


# Adjust layout
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(2, 1, figsize=(6, 8))  # Create a figure with 2 subplots

# Customizing font sizes
axis_title_fontsize = 14
axis_label_fontsize = 13
legend_fontsize = 13
tick_label_fontsize = 12  # Size of tick labels

# Plot for Version 3
axes[0].plot(time_v3, y_v3, label='Original Signal')
axes[0].plot(time_v3, out_v3, label='Echo Canceled')
axes[0].set_title('Version 3', fontsize=axis_title_fontsize)
axes[0].legend(fontsize=legend_fontsize)
axes[0].grid(color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
axes[0].set_xlabel('Time in s', fontsize=axis_label_fontsize)
axes[0].set_ylabel('Amplitude', fontsize=axis_label_fontsize)
axes[0].tick_params(axis='both', labelsize=tick_label_fontsize)

# Plot for Version 4
axes[1].plot(time_v4, y_v4, label='Original Signal')
axes[1].plot(time_v4, out_v4, label='Echo Canceled')
axes[1].set_title('Version 4', fontsize=axis_title_fontsize)
axes[1].legend(fontsize=legend_fontsize)
axes[1].grid(color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
axes[1].set_xlabel('Time in s', fontsize=axis_label_fontsize)
axes[1].set_ylabel('Amplitude', fontsize=axis_label_fontsize)
axes[1].tick_params(axis='both', labelsize=tick_label_fontsize)

# Adjust layout and show
plt.tight_layout()
plt.show()

# Separate plot for Residual Echo
plt.figure(figsize=(6, 4))
plt.plot(time_v3, res_v3, label='Version 1')
plt.plot(time_v4, res_v4, label='Version 2')
plt.legend(fontsize=legend_fontsize)
plt.xlabel('Time in s', fontsize=axis_label_fontsize)
plt.ylabel('Amplitude', fontsize=axis_label_fontsize)
plt.grid(color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
plt.tick_params(axis='both', labelsize=tick_label_fontsize)
plt.show()

# Separate plot for Version 4
plt.figure(figsize=(6, 4))
plt.plot(time_v4, y_v4, label='Original Signal')
plt.plot(time_v4, out_v4, label='Echo Canceled')
plt.legend(fontsize=legend_fontsize)
plt.xlabel('Time in s', fontsize=axis_label_fontsize)
plt.ylabel('Amplitude', fontsize=axis_label_fontsize)
plt.grid(color='gray', linestyle='-', linewidth=0.5, alpha=0.5)
plt.tick_params(axis='both', labelsize=tick_label_fontsize)
plt.show()