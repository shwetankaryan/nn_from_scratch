"""
activations.py — Activation functions from scratch.

Each activation has:
    forward(x)  — applies the function
    backward(dout) — returns gradient using cached values

Why activations matter:
    Without them, stacking linear layers = one big linear layer.
    Activations introduce non-linearity, allowing networks to learn
    complex patterns.
"""

import numpy as np


class ReLU:
    """
    Rectified Linear Unit: f(x) = max(0, x)

    Derivative:
        f'(x) = 1 if x > 0 else 0

    Advantages:
        - Simple and fast
        - Doesn't saturate for positive values (no vanishing gradient)

    Problem — Dead ReLU:
        If a neuron's input is always negative, its gradient is always 0.
        The neuron never updates. Fix: LeakyReLU or careful initialization.
    """

    def __init__(self):
        self._mask = None   # cache which values were positive

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0                  # True where x > 0
        return np.maximum(0, x)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # Gradient flows only where input was positive
        return dout * self._mask

    def __repr__(self): return "ReLU()"


class Sigmoid:
    """
    Sigmoid: f(x) = 1 / (1 + exp(-x))

    Derivative:
        f'(x) = f(x) * (1 - f(x))
        Beautiful property: derivative expressed in terms of output.

    Problem — Saturation:
        For large |x|, sigmoid → 0 or 1, gradient → 0.
        Causes vanishing gradients in deep networks.
        This is why ReLU replaced sigmoid in hidden layers.

    Still used for:
        - Binary classification output (probability between 0 and 1)
        - Gates in LSTM cells
    """

    def __init__(self):
        self._out = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        # Numerically stable sigmoid
        # For x >= 0: 1/(1+exp(-x))
        # For x < 0:  exp(x)/(1+exp(x))  — avoids exp overflow
        out = np.where(
            x >= 0,
            1 / (1 + np.exp(-x)),
            np.exp(x) / (1 + np.exp(x))
        )
        self._out = out
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # f'(x) = f(x) * (1 - f(x))
        return dout * self._out * (1 - self._out)

    def __repr__(self): return "Sigmoid()"


class Tanh:
    """
    Hyperbolic tangent: f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x))

    Derivative:
        f'(x) = 1 - tanh(x)^2 = 1 - f(x)^2

    Range: (-1, 1) — zero-centered unlike sigmoid (0, 1).
    Zero-centering helps: gradients are more balanced (not always positive).

    Still saturates for large |x| — same vanishing gradient problem as sigmoid.
    """

    def __init__(self):
        self._out = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._out = np.tanh(x)
        return self._out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        return dout * (1 - self._out ** 2)

    def __repr__(self): return "Tanh()"


class LeakyReLU:
    """
    Leaky ReLU: f(x) = x if x > 0 else alpha * x

    Fixes the dead ReLU problem by allowing a small gradient for negative inputs.
    alpha is typically 0.01.

    Derivative:
        f'(x) = 1 if x > 0 else alpha
    """

    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self._x = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return np.where(x > 0, x, self.alpha * x)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        grad = np.where(self._x > 0, 1.0, self.alpha)
        return dout * grad

    def __repr__(self): return f"LeakyReLU(alpha={self.alpha})"


class Softmax:
    """
    Softmax: converts raw scores to probabilities.

    f(x_i) = exp(x_i) / sum(exp(x_j))

    Used as the FINAL layer for multi-class classification.
    Usually paired with CrossEntropyLoss (combined for numerical stability).

    COMMON MISTAKE: applying softmax in hidden layers.
    Softmax forces outputs to sum to 1, which constrains intermediate
    representations unnecessarily. Only use at the output.
    """

    def __init__(self):
        self._out = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        # Subtract max for numerical stability
        # exp(x - max) / sum(exp(x - max)) = exp(x) / sum(exp(x))
        # but avoids overflow for large x
        x_shifted = x - x.max(axis=1, keepdims=True)
        exp_x     = np.exp(x_shifted)
        self._out = exp_x / exp_x.sum(axis=1, keepdims=True)
        return self._out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        # Jacobian of softmax is complex — in practice we combine
        # softmax + cross entropy and simplify to (p - y)
        # This standalone backward is rarely used
        N, C = self._out.shape
        dx = np.zeros_like(dout)
        for i in range(N):
            s   = self._out[i].reshape(-1, 1)
            jac = np.diagflat(s) - s @ s.T    # (C, C) Jacobian
            dx[i] = jac @ dout[i]
        return dx

    def __repr__(self): return "Softmax()"
