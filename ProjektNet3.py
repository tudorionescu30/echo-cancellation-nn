import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Dataset

# x = farend_speech
# y = s + v + d
# y = nearend_mic_fileid
# s = nearend_speech
# v = possible noise (50%)

class Wav(Dataset):
    def __init__(self, path):
        self.y = []
        self.x = []
        self.s = []

        files = Path(path).glob('*.wav')
        for file in files:
            label = file.stem.split("_fileid")[0]

            if label == "nearend_mic":
                self.y.append(str(file))
            elif label == "farend_speech":
                self.x.append(str(file))
            elif label == "nearend_speech":
                self.s.append(str(file))

        self.lenth = len(self.y) # x, y und s sollten gleich lang sein

    def __getitem__(self, index):
        y_filename = self.y[index]
        x_filename = self.x[index]
        s_filename = self.s[index]

        y, fs = torchaudio.load(y_filename)
        x, fs = torchaudio.load(x_filename)
        s, fs = torchaudio.load(s_filename)

        # Kürzung auf 4 sekunden
        wav_len = 4 # seconds
        samples = int(round(wav_len*fs))

        y_squeeze = y.squeeze()
        x_squeeze = x.squeeze()
        s_squeeze = s.squeeze()

        y_short = y_squeeze[0:samples]
        x_short = x_squeeze[0:samples]
        s_short = s_squeeze[0:samples]

        return y_short.unsqueeze(0), x_short.unsqueeze(0), s_short.unsqueeze(0)

    def __len__(self):
        return self.lenth

# create Data Loader
batch_size = 16  # adjust if necessary

PATH_TO_WAVS = Path.cwd() / "synthetic"

# file paths
train_wavs = Wav(PATH_TO_WAVS / "train")
val_wavs   = Wav(PATH_TO_WAVS / "val")
test_wavs  = Wav(PATH_TO_WAVS / "test")

# Data Loader
train_loader = DataLoader(train_wavs, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(val_wavs, batch_size=batch_size, shuffle=True)
test_loader  = DataLoader(test_wavs, batch_size=batch_size, shuffle=True)

# Move to GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------------------------------------------
# Model

class EchoCancelingEtwas(nn.Module):
    def __init__(self):
        super(EchoCancelingEtwas, self).__init__()
        # Window
        win_len = 512
        self.window = torch.sqrt(torch.hann_window(win_len, periodic=True, device=device))

        self.gru = nn.GRU(input_size=514, hidden_size=514, num_layers=2, dropout=0.25)
        self.fc = nn.Linear(514, 257)
        self.sigmoid = nn.Sigmoid()


    def forward(self, x, y):
        # Segment + FFT + Concat
        x = x.squeeze(1)
        print(f'x: {x.shape}')
        x_stft = torch.stft(x, n_fft=512, hop_length=None, return_complex=True, window=self.window)
        x_abs = x_stft.abs()

        y = y.squeeze(1)
        print(f'y: {y.shape}')
        y_stft = torch.stft(y, n_fft=512, hop_length=None, return_complex=True, window=self.window)
        y_abs = y_stft.abs()

        concat = torch.cat((x_abs, y_abs), 1)

        # Change from (batch x frequency x time) --> (batch x time x frequency)
        concat = torch.permute(concat, (0, 2, 1))

        output_gru, _ = self.gru(concat)
        output_fc = self.fc(output_gru)
        mask = self.sigmoid(output_fc)
        mask = torch.permute(mask, (0, 2, 1))

        y_vor_iFFT = y_stft * mask

        # print(f'shape vor istft: {y_vor_iFFT.shape}')

        output = torch.istft(y_vor_iFFT, n_fft=512, hop_length=None, return_complex=False, window=self.window)

        return output.unsqueeze(1)

# ------------------------------------------------------------------

model = EchoCancelingEtwas().to(device)

optimizer = torch.optim.Adam(model.parameters(), 2e-4)

loss_fn = nn.MSELoss()

# Training
def train(model, optimizer, loss_fn, train_loader, num_epochs=20):

    for epoch in range(1, num_epochs+1):

        # Training
        training_loss = 0.0
        model.train()

        for y, x, s in train_loader:

            # Move to GPU
            y, x, s = y.to(device), x.to(device), s.to(device)

            optimizer.zero_grad()
            output = model.forward(x, y)
            loss = loss_fn(output, s) # s = Target
            loss.backward()
            optimizer.step()

            training_loss += loss.item()

        avg_train_loss = training_loss / len(train_loader)

        # Validation
        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for y, x, s in valid_loader:

                # Move to GPU
                y, x, s = y.to(device), x.to(device), s.to(device)

                optimizer.zero_grad()
                output = model.forward(x, y)
                v_loss = loss_fn(output, s)
                validation_loss += v_loss.item()

            avrg_val_loss = validation_loss / len(valid_loader)

        print(f"Epoch: {epoch}/{num_epochs} - Training loss: {avg_train_loss}, Validation loss: {avrg_val_loss}")

print("training...")

num_epochs = 1
t1 = time.time()
train(model, optimizer, loss_fn, train_loader, num_epochs)
t2 = time.time()
print('training time:', t2-t1, 's')

# Testing
model.eval()

# Testing
model.eval()

file_idx = 6600
PATH_TO_WAVS = Path.cwd() / "synthetic" / "test"
y_filename = os.path.join(PATH_TO_WAVS, "nearend_mic_fileid_" + str(file_idx) + ".wav")
x_filename = os.path.join(PATH_TO_WAVS, "farend_speech_fileid_" + str(file_idx) + ".wav")
s_filename = os.path.join(PATH_TO_WAVS, "nearend_speech_fileid_" + str(file_idx) + ".wav")

y, fs = torchaudio.load(y_filename)
x, fs = torchaudio.load(x_filename)
s, fs = torchaudio.load(s_filename)
y = y.unsqueeze(0)
x = x.unsqueeze(0)
s = s.unsqueeze(0)

# Move to GPU
y, x, s = y.to(device), x.to(device), s.to(device)

with torch.no_grad():
    out = model.forward(x, y)

# Move back to CPU for saving
y, x, s, out = y.cpu(), x.cpu(), s.cpu(), out.cpu()

# Save output
fs = 16000
torchaudio.save("y.wav", y.squeeze(0), fs)
torchaudio.save("x.wav", x.squeeze(0), fs)
torchaudio.save("s.wav", s.squeeze(0), fs)
torchaudio.save("out.wav", out.squeeze(0), fs)

# Number of parameters (Million)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Model size: ", total_params * 1e-6, "M");
