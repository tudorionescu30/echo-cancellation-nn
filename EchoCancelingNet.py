from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchaudio
from torch.utils.data import DataLoader, Dataset


# (see chapter 6 Ian Pointer)
class Wav(Dataset):
    def __init__(self, path):
        files = Path(path).glob('*.wav')
        self.items = [str(f) for f in files]
        self.lenth = len(self.items)

    def __getitem__(self, index):
        filename = self.items[index]
        data, fs = torchaudio.load(filename)

        if str(filename).split("_")[-1].replace(".wav", "") == "lpb":
            input = data
        else:
            target = data


        return (target.unsqueeze(0), input.unsqueeze(0))

    def __len__(self):
        return self.lenth


# # test if chanels can be run separately
# PATH_TO_WAV = Path.cwd() / "test"
# test_wav = Wav(PATH_TO_WAV)
# target, input = list(test_wav)[0]
# print(target.size())
# print(input.size())



# create Data Loader
batch_size = 1  # adjust if necessary

PATH_TO_WAVS = Path.cwd()

# file paths
train_wavs = Wav(PATH_TO_WAVS / "train")
val_wavs = Wav(PATH_TO_WAVS / "val")
test_wavs = Wav(PATH_TO_WAVS / "test")

# load data
train_loader = DataLoader(train_wavs, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_wavs, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_wavs, batch_size=batch_size, shuffle=True)

print("DataLoader: ✔")

# -----------------------------------------------------------------------------------------------------------------------------

kernel_size = 64

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Model
class ProjektNet(nn.Module):
    def __init__(self):
        super(ProjektNet, self).__init__()
        self.conv1 = nn.Conv1d(1, 1, kernel_size=kernel_size)

    def forward(self, x):
        x = nn.functional.pad(x, (kernel_size-1, 0))
        x = self.conv1(x)
        return x

# initialize class
model = ProjektNet().to(device)

# Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Loss Function
loss_fn = torch.nn.MSELoss()

# Normalisation
normalisation = torch.nn.LayerNorm()



# Training
def train_and_validate(model, optimizer, loss_fn, train_loader, val_loader, num_epochs=20):
    k = 0
    for epoch in range(1, num_epochs+1):

        model.train()
        training_loss = 0.0
        # each training .wav-file gets included in training
        for data in train_loader:
            target, input = data
            target, input = target.to(device), input.to(device)  # Move data to GPU

            # actual training
            optimizer.zero_grad()
            output = model(input)
            loss = loss_fn(output, target)
            loss.backward()
            optimizer.step()

            # calculate trainings loss
            training_loss += loss.data.item() * input.size(0)
            loss_dB[k] = 10 * np.log10(loss.data.item())
            k += 1

        avrg_training_loss = training_loss / len(train_loader)


        # Validation
        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                target, input = data
                target, input = target.to(device), input.to(device)  # Move data to GPU

                # actual validation
                optimizer.zero_grad()
                output = model(input)
                loss = loss_fn(output, target)
                validation_loss += loss.item()

        avrg_val_loss = validation_loss / len(val_loader)


        print(f"Epoch {epoch}/{num_epochs} - Training loss: {avrg_training_loss}, Validation loss: {avrg_val_loss}")


num_epochs = 1
loss_dB = np.zeros(int(num_epochs*len(train_loader.dataset)/batch_size))

train_and_validate(model, optimizer, loss_fn, train_loader, val_loader, num_epochs)

# plot loss in dB for visualisation of progress
plt.figure()
plt.plot(loss_dB)
plt.title("Error dB")
plt.xlabel("step")
plt.ylabel("loss")
#plt.savefig('error_dB.png')
plt.show()


# -----------------------------------------------------------------------------------------------------------------------------

model.eval()

# test with one .wav-file chosen from test folder
num_testfile = 1
target, input = test_wavs[num_testfile]
# Move data to GPU
target, input = target.to(device), input.to(device)

# calculate output and the error to the target
with torch.no_grad():
    output = model(input)
    error = target - output


# Move tensors back to CPU for saving and plotting
target = target.cpu()
input = input.cpu()
output = output.cpu()
error = error.cpu()

W = list(model.parameters())
W = W[0][0][0].cpu()

# plot calculated impulse response
plt.plot(W.tolist())
plt.xlabel('samples')
plt.ylabel('magnitude')
plt.savefig('output_Impulsantwort_reverb.png')
plt.show()

# save calculated target, output and error in .wav for audibilty
fs = 16000
torchaudio.save("original_target.wav", target, fs)
torchaudio.save("original_right.wav", input, fs)
torchaudio.save("output.wav", output, fs)
torchaudio.save("error.wav", error, fs)

#datei = open('output_reverb.txt', 'a')
#datei.write(str(W.tolist()))
#datei.close()
