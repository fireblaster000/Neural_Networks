# Baby Names Generator & Audio Classification with Neural Networks

This repository contains two main projects:

1. **Character-Level Neural Network Language Model for Baby Name Generation**
2. **Audio Classification using Neural Networks (AudioMNIST Dataset)**

---

## 1. Baby Name Generation (Character-Level Neural Network)

### Overview

This project implements a character-level language model using PyTorch to generate baby names. The model is trained on a large dataset of real baby names (`names.txt`). It learns to predict the next character in a name given a context of previous characters, allowing it to generate new, plausible names.

### Files

- `CharacterLevelNeuralNetwork.ipynb`: Jupyter notebook containing all code and explanations for the name generation model.
- `names.txt`: Dataset of baby names (one per line).
- `bengio-lm.jpeg`: Illustration from Bengio et al. (2003) referenced in the notebook.

### Main Steps

- **Data Preparation**: Reads names, builds character vocabulary, encodes names as sequences of indices.
- **Dataset Construction**: Creates context-target pairs for training (e.g., context: `..o` → target: `l`).
- **Model Architecture**: Multilayer Perceptron (MLP) with an embedding layer for character representations.
- **Training**: Trains the model to predict the next character given a context.
- **Generation**: Samples new names by iteratively predicting the next character until an end-of-name token is produced.

### Usage

Open `CharacterLevelNeuralNetwork.ipynb` in Jupyter or VS Code and run all cells. The notebook will train the model and generate new baby names.

---

## 2. Audio Classification (AudioMNIST)

### Overview

This project classifies spoken digits using neural networks. It uses the [AudioMNIST](https://github.com/soerenab/AudioMNIST) dataset, extracts MFCC features from audio files, and trains a deep neural network to recognize digits from speech.

### Files

- `AudioClassification_NeuralNetworks.ipynb`: Jupyter notebook with code and explanations for audio classification.
- AudioMNIST dataset (not included; see [AudioMNIST GitHub](https://github.com/soerenab/AudioMNIST) for download instructions).

### Main Steps

- **Feature Extraction**: Uses `librosa` to extract 40 MFCC features from each `.wav` file.
- **Dataset Creation**: Loads features and labels, splits into training and test sets.
- **Model Architecture**: Deep feedforward neural network with batch normalization and dropout.
- **Training**: Trains the model to classify digits (0–9) from audio samples.
- **Evaluation**: Plots loss and accuracy curves, saves the trained model.
- **Inference**: Predicts the digit from a random audio sample and reports confidence.

### Usage

1. Download and extract the AudioMNIST dataset.
2. Update the file paths in the notebook as needed.
3. Open `AudioClassification_NeuralNetworks.ipynb` in Jupyter or VS Code and run all cells.

---

## Requirements

- Python 3.7+
- PyTorch
- NumPy
- Matplotlib
- Librosa
- scikit-learn
- tqdm
- IPython (for audio playback in notebooks)

Install dependencies with:

```sh
pip install torch numpy matplotlib librosa scikit-learn tqdm ipython
```

---

## How to Run

1. **Open the notebooks** in Jupyter or VS Code.
2. **Run all cells** to execute the code and view results.
3. For audio classification, ensure the AudioMNIST dataset is available and paths are correct.

---

## References

- Bengio, Y., Ducharme, R., Vincent, P., & Jauvin, C. (2003). [A Neural Probabilistic Language Model](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)
- [AudioMNIST Dataset](https://github.com/soerenab/AudioMNIST)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Librosa Documentation](https://librosa.org/doc/latest/index.html)

---

## License

This project is for educational purposes.
