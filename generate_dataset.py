import os
import time

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import signal

#-------------------------------------------------------------------------------

fs = 16000
num_chn = 2
n_sec = 10
signal_len = fs * n_sec
uniform_noise = True
nrev = 64
tau60 = 1/8
ref = 1
mic = 0

train_files = 512
train_path = './train/'

val_files = 256
val_path = './val/'

test_files = 256
test_path = './test/'

t1 = time.time()

path = train_path
if not os.path.exists(path):
  os.mkdir(path)

path = val_path
if not os.path.exists(path):
  os.mkdir(path)

path = test_path
if not os.path.exists(path):
  os.mkdir(path)

alpha = 10 ** (-3. / (tau60 * fs))
a = np.sqrt(1 - 10 ** (-3. / nrev * 2))
h_reverb = np.multiply(a*np.power(alpha,range(0,nrev)), np.random.uniform(0., 1., nrev))
print('Number of (rows,cols)', np.shape(h_reverb))
print('Energy of h:', np.dot(h_reverb, h_reverb))

kk = 0
x = np.zeros((signal_len, num_chn))

for nn in range(train_files):
    if uniform_noise:
        x[:,ref] = np.random.uniform(-0.5, 0.5, signal_len)
    else:
        x[:,ref] = np.random.randn(signal_len)
    x[:,mic] = signal.lfilter(h_reverb, 1.0, x[:,ref])
    sf.write(train_path + 'file' + str(kk) + '.wav', x, fs, 'FLOAT')
    kk += 1

for nn in range(val_files):
    if uniform_noise:
        x[:,ref] = np.random.uniform(-0.5, 0.5, signal_len)
    else:
        x[:,ref] = np.random.randn(signal_len)
    x[:,mic] = signal.lfilter(h_reverb, 1.0, x[:,ref])
    sf.write(val_path + 'file' + str(kk) + '.wav', x, fs, 'FLOAT')
    kk += 1

for nn in range(test_files):
    if uniform_noise:
        x[:,ref] = np.random.uniform(-0.5, 0.5, signal_len)
    else:
        x[:,ref] = np.random.randn(signal_len)
    x[:,mic] = signal.lfilter(h_reverb, 1.0, x[:,ref])
    sf.write(test_path + 'file' + str(kk) + '.wav', x, fs, subtype='FLOAT', format='WAV')
    kk += 1

t2 = time.time()

print('Time:', t2-t1, 's')

#-------------------------------------------------------------------------------

# datei = open('reverb.txt', 'a')
# datei.write(str(h_reverb))
# datei.close()

plt.plot(h_reverb)
# plt.title("Impulse Response")
plt.xlabel("k")
plt.ylabel("h[k]")

plt.savefig('Impulse_Response.png')
plt.show()
