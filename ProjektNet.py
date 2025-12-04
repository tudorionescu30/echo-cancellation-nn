from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset


# (siehe Kapittel 6 Ian Pointer)
class Wav(Dataset):
    def __init__(self, path):
        files = Path(path).glob('*.wav')
        self.items = [str(f) for f in files]
        self.lenth = len(self.items)

    def __getitem__(self, index):
        filename = self.items[index]
        data, fs = torchaudio.load(filename)

        left = data[0].to(dtype=torch.float32)      # data[0] und data[1] sind beide 1D Tensoren, also "np.transpose()" würde kein effekt haben.
        right = data[1].to(dtype=torch.float32)     # data[0] und data[1] sind schon Tensoren, daher anstatt "torch.tensor()", einfach ".to(dtype)" benutzen.

        return (left, right)

    def __len__(self):
        return self.lenth


# # Test ob es funktioniert die bedein Kanäle separat zu haben
# PATH_TO_WAV = Path.cwd() / "Projekt - local" / "test"
# test_wav = Wav(PATH_TO_WAV)
# left, right = list(test_wav)[0]
# print(left)
# print(right)



# Data Loader erstellen
batch_size = 64     # kann man damit ausprobieren

PATH_TO_WAVS = Path.cwd() / "Projekt"

train_wavs = Wav(PATH_TO_WAVS / "train")
val_wavs = Wav(PATH_TO_WAVS / "val")
test_wavs = Wav(PATH_TO_WAVS / "test")

train_loader = DataLoader(train_wavs, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_wavs, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_wavs, batch_size=batch_size, shuffle=True)




















#train_data_path = "D:\JadeHS\Semester 5\Projekt 1\Projekt - local"
#train_data = torchaudio.datasets.AudioFolder(root=train_data_path)




# fs, data = wavfile.read("Projekt - local/test/file768.wav")


# def create_data_loader(train_data, batch_size):
#     train_dataloader = DataLoader(train_data, batch_size=batch_size)
#     return train_dataloader


# train_dataloader = create_data_loader(data, 128)



# data = np.transpose(data.astype(float))
# print(data)


# # Channel 0 = left - mit Echo
# # Channel 1 = right - ohne Echo
# left = torch.tensor(np.transpose(data[0]), dtype=torch.float32)
# right = torch.tensor(np.transpose(data[1]), dtype=torch.float32)







# plt.figure(figsize=(10,8))
# plt.plot(data)
# plt.show()