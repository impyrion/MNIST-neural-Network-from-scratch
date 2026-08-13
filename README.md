MNIST Neural Network From Scratch

A first-principles handwritten-digit classifier built with NumPy, without TensorFlow, PyTorch, Keras, or a pre-built neural-network classifier.

The goal of this project is not only to recognize digits, but to understand what happens inside a neural network: matrix multiplication, activations, Softmax, loss, backpropagation, gradients, and parameter updates.

> Project story: I understood the architecture of a neural network. I wanted to understand what actually happens inside it, so I built one from scratch.

## Architecture

```text
28 × 28 image
     │
     ▼
  784 inputs
     │
     ▼
Dense layer
 128 neurons
     │
    ReLU
     │
     ▼
Dense layer
  10 neurons
     │
   Softmax
     │
     ▼
Digit: 0–9
```

The original implementation started with a `784 → 10 → 10` network and later experimented with hidden-layer sizes of 128 and 110. The original notebook reported **91.3% held-out accuracy** for the initial 10-neuron model, **92.4% validation accuracy** in the hidden-size experiment, and 92.8% for the best lambda tested in its regularization experiment. These numbers are preserved as results from the original notebook, not as claims that the cleaned implementation has been rerun. 

What is implemented?

- MNIST CSV loading and shuffling
- Pixel normalization from `[0, 255]` to `[0, 1]`
- Fully connected (dense) layers
- He initialization
- ReLU activation
- Softmax output
- One-hot encoding
- Categorical cross-entropy loss
- Backpropagation using the chain rule
- Full-batch gradient descent
- L2 regularization
- Accuracy evaluation
- Hyperparameter experiments for hidden-layer size and regularization strength
- Single-image inference and visualization

Why ReLU and Softmax?

ReLU

`ReLU(x) = max(0, x)` is used in the hidden layer to introduce non-linearity. Without a non-linear activation, stacking dense linear transformations would collapse into one linear transformation and the network would have limited ability to learn the complex patterns in handwritten digits.

### Softmax

The output layer has 10 mutually exclusive classes. Softmax converts the 10 raw output scores (logits) into a probability distribution whose values sum to 1. The class with the largest probability becomes the prediction.

Training flow

```text
Input X
  │
  ├──► Z1 = W1X + b1
  │        │
  │       ReLU
  │        │
  │       A1
  │        │
  ├──► Z2 = W2A1 + b2
  │        │
  │      Softmax
  │        │
  ▼        A2
Prediction
  │
  ▼
Cross-entropy loss
  │
  ▼
Backpropagation
  │
  ▼
Gradients dW/db
  │
  ▼
Gradient descent
  │
  └──────────────► repeat
```

For Softmax + cross-entropy, the output-layer gradient simplifies to:

```text
dZ2 = A2 - Y
```

This is one of the central equations in the project.

Repository structure

```text
mnist-neural-network-from-scratch/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── CONTRIBUTING.md
├── CITATION.cff
├── src/
│   ├── __init__.py
│   └── mnist_nn.py
├── notebooks/
│   ├── original_notebook.ipynb
│   └── mnist_neural_network_from_scratch.ipynb
└── assets/
    └── architecture-math-design.jpeg
```

The handwritten architecture/math design is included because it documents the design stage that came before the implementation.

Getting started

1. Clone the repository

```bash
git clone https://github.com/<YOUR-USERNAME>/mnist-neural-network-from-scratch.git
cd mnist-neural-network-from-scratch
```

2. Create an environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```powershell
.venv\Scripts\activate
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Use the notebook

Open:

```text
notebooks/mnist_neural_network_from_scratch.ipynb
```

The notebook is designed as an educational walkthrough, while `notebooks/original_notebook.ipynb` preserves the original first implementation.

Dataset

This project uses the Kaggle Digit Recognizer / MNIST-style CSV format: one label column followed by 784 pixel columns.

Place the training CSV at a path accessible to the notebook, then update the loading cell if necessary.

Important methodological note

The original notebook used the held-out `data_test` split while searching for the best regularization value. That means the split was functioning as a validation set during that experiment rather than as a completely untouched final test set.

The cleaned implementation separates the roles conceptually:

```text
Training set   → learn weights and biases
Validation set → choose hyperparameters
Test set       → final evaluation
```

The original reported numbers are therefore labeled as original notebook results** rather than reproduced benchmark claims.

Learning outcomes

This project helped turn abstract equations into executable operations:

- `W = X + b` is a neuron layer.
- ReLU introduces non-linearity.
- Softmax converts logits into class probabilities.
- Cross-entropy measures how wrong the probability distribution is.
- Backpropagation applies the chain rule to determine parameter gradients.
- Gradient descent uses those gradients to update the parameters.

Limitations and next steps

This is intentionally a small educational network. Possible extensions include:

- mini-batch gradient descent
- better learning-rate schedules
- confusion matrix and per-class metrics
- automated hyperparameter search
- a second hidden layer
- a convolutional neural network
- comparison with PyTorch/TensorFlow implementations
- saving and loading trained parameters

License

MIT License. See [`LICENSE`](LICENSE).

Author

Tanmay Shukla

This repository represents my first neural network implemented from the mathematical foundations rather than from a high-level deep-learning framework.
