"""
loss.py — Loss functions from scratch.

Each loss has:
    forward(y_pred, y_true)  — computes scalar loss
    backward()               — returns gradient w.r.t. y_pred
"""

import numpy as np


class MSELoss:
    """
    Mean Squared Error: L = mean((y_pred - y_true)^2)

    Gradient: dL/dy_pred = 2 * (y_pred - y_true) / N

    Used for regression problems.
    """

    def __init__(self):
        self._diff = None
        self._N    = None

    def forward(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        self._diff = y_pred - y_true
        self._N    = y_pred.shape[0]
        return float(np.mean(self._diff ** 2))

    def backward(self) -> np.ndarray:
        return 2 * self._diff / self._N


class CrossEntropyLoss:
    """
    Cross-entropy loss for multi-class classification.

    Combines Softmax + NegativeLogLikelihood for numerical stability.

    L = -mean(sum(y_true * log(softmax(y_pred)), axis=1))

    Gradient (combined softmax + CE):
        dL/d(logits) = (softmax(logits) - y_true) / N

    This simplified gradient is why we combine softmax and CE —
    the Jacobian of softmax cancels with CE derivative beautifully.

    y_true can be:
        - Integer class indices: (N,)
        - One-hot encoded:       (N, C)
    """

    def __init__(self):
        self._probs  = None
        self._y_true = None
        self._N      = None

    def forward(self, logits: np.ndarray, y_true: np.ndarray) -> float:
        N = logits.shape[0]
        self._N = N

        # Softmax (numerically stable)
        shifted  = logits - logits.max(axis=1, keepdims=True)
        exp_x    = np.exp(shifted)
        probs    = exp_x / exp_x.sum(axis=1, keepdims=True)
        self._probs = probs

        # Convert integer labels to one-hot if needed
        if y_true.ndim == 1:
            one_hot = np.zeros_like(probs)
            one_hot[np.arange(N), y_true.astype(int)] = 1.0
            self._y_true = one_hot
        else:
            self._y_true = y_true

        # Cross-entropy: -mean(sum(y_true * log(probs)))
        log_probs = np.log(probs + 1e-12)    # clip to avoid log(0)
        loss = -np.sum(self._y_true * log_probs) / N
        return float(loss)

    def backward(self) -> np.ndarray:
        # Combined softmax + CE gradient: (probs - y_true) / N
        return (self._probs - self._y_true) / self._N


class BinaryCrossEntropyLoss:
    """
    Binary cross-entropy for binary classification.

    L = -mean(y * log(p) + (1-y) * log(1-p))
    where p = sigmoid(logits)

    Gradient: dL/d(logits) = (sigmoid(logits) - y) / N
    """

    def __init__(self):
        self._p = None
        self._y = None
        self._N = None

    @staticmethod
    def _sigmoid(x):
        return np.where(x >= 0,
                        1 / (1 + np.exp(-x)),
                        np.exp(x) / (1 + np.exp(x)))

    def forward(self, logits: np.ndarray, y_true: np.ndarray) -> float:
        self._p = self._sigmoid(logits)
        self._y = y_true
        self._N = len(y_true)
        p = np.clip(self._p, 1e-12, 1 - 1e-12)
        return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1 - p)))

    def backward(self) -> np.ndarray:
        return (self._p - self._y) / self._N
