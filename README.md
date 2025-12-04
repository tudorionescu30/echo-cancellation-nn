# Echo Cancellation Neural Network 🔊

A deep learning approach to acoustic echo cancellation using convolutional neural networks.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org)

## About

This project implements a neural network-based acoustic echo cancellation (AEC) system. Unlike traditional adaptive filter approaches (like LMS or NLMS), this solution uses deep learning to model and remove acoustic echoes from audio signals.

Developed as part of the "Projekt 1" course at Jade University, this project explores how convolutional neural networks can learn the impulse response of a room and cancel the resulting echo in real-time.

## Features

- 🎯 1D Convolutional Neural Network for echo estimation
- 📊 Synthetic dataset generation with configurable reverb
- 🔧 Modular architecture for experimentation
- 📈 Training visualization and evaluation metrics

## How It Works

### The Problem
When audio from a speaker is picked up by a microphone in the same room, it creates an echo. Traditional AEC systems use adaptive filters to estimate and subtract this echo, but they struggle with:
- Non-linear distortions
- Rapidly changing acoustic environments
- Double-talk scenarios

### The Solution
Our neural network learns to:
1. Take the far-end signal (what's being played through the speaker)
2. Estimate what the echo will sound like in the room
3. Subtract this estimate from the microphone signal

## Project Structure

```
├── EchoCancelingNet.py    # Main neural network and training pipeline
├── ProjektNet.py          # Alternative network architectures
├── ProjektNet2.py         # Experimental variations
├── ProjektNet3.py         # Additional experiments
├── generate_dataset.py    # Synthetic data generation with reverb
├── Auswertung.py          # Evaluation and analysis
├── sort_data.py           # Data organization utilities
├── ProjektNet.ipynb       # Jupyter notebook experiments
└── Impulse_Response.png   # Visualization of generated impulse response
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/echo-cancellation-nn.git
cd echo-cancellation-nn

# Install dependencies
pip install torch torchaudio numpy scipy matplotlib soundfile
```

## Usage

### Generate Training Data
```python
python generate_dataset.py
```

This creates synthetic training data by:
1. Generating random noise signals
2. Applying a reverb impulse response to simulate room acoustics
3. Saving paired (clean, reverberant) audio files

### Train the Model
```python
python EchoCancelingNet.py
```

### Model Architecture

```python
class ProjektNet(nn.Module):
    def __init__(self):
        super(ProjektNet, self).__init__()
        self.conv1 = nn.Conv1d(1, 1, kernel_size=64)

    def forward(self, x):
        x = nn.functional.pad(x, (kernel_size-1, 0))
        x = self.conv1(x)
        return x
```

The network uses:
- **1D Convolution**: Learns the inverse filter to cancel echo
- **Causal Padding**: Ensures real-time processing capability
- **MSE Loss**: Minimizes difference between predicted and clean signal

## Dataset Generation

The synthetic dataset simulates room acoustics using:
- **Exponentially decaying impulse response**
- **Configurable RT60** (reverberation time)
- **Random noise inputs**

```python
tau60 = 1/8  # Reverberation time factor
alpha = 10 ** (-3. / (tau60 * fs))
h_reverb = a * np.power(alpha, range(0, nrev)) * np.random.uniform(0., 1., nrev)
```

## Results

The network successfully learns to estimate and cancel echoes in:
- ✅ Synthetic test data
- ✅ Stationary acoustic conditions
- ⚠️ Real-world scenarios (requires more training data)

## Related Work

This project was inspired by:
- AEC Challenge (ICASSP 2022/2023)
- Deep Learning approaches to speech enhancement
- Ian Pointer's "Programming PyTorch for Deep Learning"

## Future Improvements

- [ ] Implement recurrent layers for better temporal modeling
- [ ] Add double-talk detection
- [ ] Train on real-world AEC challenge datasets
- [ ] Optimize for real-time inference

## License

MIT License

## Author

**Tudor Ionescu**  
Jade University of Applied Sciences  
Projekt 1 - Audio Signal Processing with Neural Networks
