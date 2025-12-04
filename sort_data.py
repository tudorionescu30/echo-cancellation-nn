from pathlib import Path
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset
import soundfile as sf


class Wav(Dataset):
    def __init__(self, path):
        files = Path(path).glob('*.wav')
        self.items = [str(f) for f in files]
        self.lenth = len(self.items)

    def __getitem__(self, index):
        filename = self.items[index]
        data, fs = torchaudio.load(filename)

        return data
    
    def __len__(self):
        return self.lenth

# create Data Loader 
batch_size = 1  # adjust if necessary

PATH_TO_WAVS = Path.cwd()

# file paths
echo_signal_wav = Wav(PATH_TO_WAVS / "synthetic\echo_signal")
farend_speech_wav = Wav(PATH_TO_WAVS / "synthetic\\farend_speech")
nearend_mic_signal_wav = Wav(PATH_TO_WAVS / "synthetic\\nearend_mic_signal")
nearend_speech_wav = Wav(PATH_TO_WAVS / "synthetic\\nearend_speech")

train_path = "synthetic\\train"
val_path = "synthetic\\val"
test_path = "synthetic\\test"

path = train_path
if not os.path.exists(path):
  os.mkdir(path)

path = val_path
if not os.path.exists(path):
  os.mkdir(path)

path = test_path
if not os.path.exists(path):
  os.mkdir(path)

fs = 16000
# for idx in range(0,3300):
#     wav_file_echo = echo_signal_wav[idx]
#     torchaudio.save(f'{train_path}\echo_fileid_{idx}.wav', wav_file_echo, fs)

#     wav_file_farend = farend_speech_wav[idx]
#     torchaudio.save(f'{train_path}\\farend_speech_fileid_{idx}.wav', wav_file_farend, fs)

#     wav_file_nearend_mic = nearend_mic_signal_wav[idx]
#     torchaudio.save(f'{train_path}\\nearend_mic_fileid_{idx}.wav', wav_file_nearend_mic, fs)

#     wav_file_nearend = nearend_speech_wav[idx]
#     torchaudio.save(f'{train_path}\\nearend_speech_fileid_{idx}.wav', wav_file_nearend, fs)

# for idx in range(3300,6600):
#     wav_file_echo = echo_signal_wav[idx]
#     torchaudio.save(f'{val_path}\echo_fileid_{idx}.wav', wav_file_echo, fs)

#     wav_file_farend = farend_speech_wav[idx]
#     torchaudio.save(f'{val_path}\\farend_speech_fileid_{idx}.wav', wav_file_farend, fs)

#     wav_file_nearend_mic = nearend_mic_signal_wav[idx]
#     torchaudio.save(f'{val_path}\\nearend_mic_fileid_{idx}.wav', wav_file_nearend_mic, fs)

#     wav_file_nearend = nearend_speech_wav[idx]
#     torchaudio.save(f'{val_path}\\nearend_speech_fileid_{idx}.wav', wav_file_nearend, fs)

for idx in range(6600,9900):
    wav_file_echo = echo_signal_wav[idx]
    torchaudio.save(f'{test_path}\echo_fileid_{idx}.wav', wav_file_echo, fs)

    wav_file_farend = farend_speech_wav[idx]
    torchaudio.save(f'{test_path}\\farend_speech_fileid_{idx}.wav', wav_file_farend, fs)

    wav_file_nearend_mic = nearend_mic_signal_wav[idx]
    torchaudio.save(f'{test_path}\\nearend_mic_fileid_{idx}.wav', wav_file_nearend_mic, fs)

    wav_file_nearend = nearend_speech_wav[idx]
    torchaudio.save(f'{test_path}\\nearend_speech_fileid_{idx}.wav', wav_file_nearend, fs)


# load data
# train_loader = DataLoader(train_wavs, batch_size=batch_size, shuffle=True)
# val_loader = DataLoader(val_wavs, batch_size=batch_size, shuffle=True)
# test_loader = DataLoader(test_wavs, batch_size=batch_size, shuffle=True)

