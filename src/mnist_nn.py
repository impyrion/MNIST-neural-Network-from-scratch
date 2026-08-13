"""A small fully-connected MNIST classifier implemented with NumPy.

The implementation intentionally avoids TensorFlow/PyTorch so the core mechanics
of forward propagation, backpropagation and gradient descent remain visible.
"""

import numpy as np


def init_params(input_size=784, hidden_size=128, output_size=10, seed=None):
    rng = np.random.default_rng(seed)
    W1 = rng.standard_normal((hidden_size, input_size)) * np.sqrt(2 / input_size)
    b1 = np.zeros((hidden_size, 1))
    W2 = rng.standard_normal((output_size, hidden_size)) * np.sqrt(2 / hidden_size)
    b2 = np.zeros((output_size, 1))
    return W1, b1, W2, b2


def relu(Z):
    return np.maximum(Z, 0)


def relu_derivative(Z):
    return (Z > 0).astype(float)


def softmax(Z):
    # Subtracting the column maximum prevents exp() overflow without changing
    # the resulting softmax probabilities.
    Z_shifted = Z - np.max(Z, axis=0, keepdims=True)
    exp_Z = np.exp(Z_shifted)
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)


def one_hot(Y, num_classes=10):
    encoded = np.zeros((num_classes, Y.size))
    encoded[Y, np.arange(Y.size)] = 1
    return encoded


def forward_prop(W1, b1, W2, b2, X):
    Z1 = W1 @ X + b1
    A1 = relu(Z1)
    Z2 = W2 @ A1 + b2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2


def cross_entropy_loss(A2, Y_one_hot, W1=None, W2=None, lambd=0.0):
    m = Y_one_hot.shape[1]
    eps = 1e-12
    data_loss = -np.sum(Y_one_hot * np.log(A2 + eps)) / m
    if W1 is not None and W2 is not None and lambd:
        reg_loss = (lambd / (2 * m)) * (np.sum(W1**2) + np.sum(W2**2))
        return data_loss + reg_loss
    return data_loss


def backward_prop(Z1, A1, A2, W1, W2, X, Y_one_hot, lambd=0.0):
    m = X.shape[1]
    dZ2 = A2 - Y_one_hot
    dW2 = (dZ2 @ A1.T) / m + (lambd / m) * W2
    db2 = np.sum(dZ2, axis=1, keepdims=True) / m

    dZ1 = (W2.T @ dZ2) * relu_derivative(Z1)
    dW1 = (dZ1 @ X.T) / m + (lambd / m) * W1
    db1 = np.sum(dZ1, axis=1, keepdims=True) / m
    return dW1, db1, dW2, db2


def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate):
    W1 = W1 - learning_rate * dW1
    b1 = b1 - learning_rate * db1
    W2 = W2 - learning_rate * dW2
    b2 = b2 - learning_rate * db2
    return W1, b1, W2, b2


def predict(A2):
    return np.argmax(A2, axis=0)


def accuracy(predictions, Y):
    return np.mean(predictions == Y)


def train(X, Y, learning_rate=0.1, iterations=500, lambd=0.0,
          hidden_size=128, seed=None, log_every=100):
    W1, b1, W2, b2 = init_params(hidden_size=hidden_size, seed=seed)
    Y_one_hot = one_hot(Y)
    history = {"loss": [], "accuracy": []}

    for i in range(iterations + 1):
        Z1, A1, _, A2 = forward_prop(W1, b1, W2, b2, X)
        loss = cross_entropy_loss(A2, Y_one_hot, W1, W2, lambd)
        preds = predict(A2)
        acc = accuracy(preds, Y)

        if i % log_every == 0 or i == iterations:
            history["loss"].append((i, float(loss)))
            history["accuracy"].append((i, float(acc)))
            print(f"Iteration {i:4d} | loss={loss:.4f} | accuracy={acc:.4f}")

        if i == iterations:
            break

        dW1, db1, dW2, db2 = backward_prop(
            Z1, A1, A2, W1, W2, X, Y_one_hot, lambd
        )
        W1, b1, W2, b2 = update_params(
            W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate
        )

    return (W1, b1, W2, b2), history


def evaluate(params, X, Y):
    W1, b1, W2, b2 = params
    _, _, _, A2 = forward_prop(W1, b1, W2, b2, X)
    preds = predict(A2)
    return accuracy(preds, Y), preds
