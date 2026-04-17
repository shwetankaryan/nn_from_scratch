"""
layer.py — Linear layer from scratch using numpy only.

A linear layer computes: output = X @ W.T + b

Shapes:
    X:      (N, in_features)   — N samples, each with in_features values
    W:      (out_features, in_features)
    b:      (out_features,)
    output: (N, out_features)

Common mistakes:
    - Forgetting to average gradients over the batch (divide by N)
    - Wrong transpose in backward pass
    - Bias gradient wrong shape
"""

import numpy as np


class Linear:
    """
    Fully connected (dense) layer.

    Parameters
    ----------
    in_features:  number of input features
    out_features: number of output neurons
    """

    def __init__(self, in_features: int, out_features: int):
        self.in_features  = in_features
        self.out_features = out_features

        # He initialization — good default for ReLU networks
        # Scale by sqrt(2/in_features) to keep variance stable across layers
        self.W = np.random.randn(out_features, in_features) * np.sqrt(2.0 / in_features)
        self.b = np.zeros(out_features)

        # Gradients — set during backward pass
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

        # Cache input for backward pass
        self._X = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward pass: output = X @ W.T + b

        Args:
            X: (N, in_features)

        Returns:
            out: (N, out_features)
        """
        assert X.ndim == 2, f"Expected 2D input (N, features), got shape {X.shape}"
        assert X.shape[1] == self.in_features, (
        f"Expected {self.in_features} features, got {X.shape[1]}. Full shape: {X.shape}"
        )
        
        self._X = X                          # cache for backward
        return X @ self.W.T + self.b         # (N, in) @ (in, out) + (out,) = (N, out)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Backward pass — compute gradients.

        Given dL/d(output) = dout, compute:
            dL/dW = dout.T @ X           (out_features, in_features)
            dL/db = sum(dout, axis=0)    (out_features,)
            dL/dX = dout @ W             (N, in_features)

        Args:
            dout: (N, out_features) — upstream gradient

        Returns:
            dX: (N, in_features) — gradient to pass to previous layer
        """
        N = self._X.shape[0]

        # Gradient w.r.t weights: average over batch
        # dout.T: (out, N) @ X: (N, in) = (out, in) — same shape as W
        self.dW = dout.T @ self._X / N

        # Gradient w.r.t bias: sum over batch, average
        # COMMON MISTAKE: forgetting axis=0 → wrong shape
        self.db = dout.sum(axis=0) / N

        # Gradient w.r.t input: pass upstream
        # dout: (N, out) @ W: (out, in) = (N, in)
        dX = dout @ self.W
        return dX

    def parameters(self):
        """Return list of (param, grad) tuples for optimizer."""
        return [(self.W, self.dW), (self.b, self.db)]

    def __repr__(self):
        return f"Linear(in={self.in_features}, out={self.out_features})"
