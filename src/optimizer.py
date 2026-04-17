"""
optimizer.py — Optimizers from scratch.

Optimizers update model parameters using computed gradients.

Covered:
    SGD          — vanilla gradient descent
    SGD+Momentum — adds velocity to smooth updates
    Adam         — adaptive learning rates per parameter
"""

import numpy as np
from typing import List, Tuple


class SGD:
    """
    Stochastic Gradient Descent.

    Update rule: W = W - lr * dW

    Simple but slow to converge. Sensitive to learning rate choice.
    """

    def __init__(self, lr: float = 0.01):
        self.lr = lr

    def step(self, parameters: List[Tuple[np.ndarray, np.ndarray]]):
        """
        parameters: list of (param, grad) tuples from layer.parameters()
        """
        for param, grad in parameters:
            param -= self.lr * grad


class SGDMomentum:
    """
    SGD with Momentum.

    Maintains a velocity vector that accumulates gradients.
    Helps escape local minima and speeds up convergence.

    Update rule:
        v = momentum * v - lr * dW
        W = W + v

    Intuition: like a ball rolling downhill —
    it builds up speed in consistent directions
    and slows in oscillating directions.
    """

    def __init__(self, lr: float = 0.01, momentum: float = 0.9):
        self.lr       = lr
        self.momentum = momentum
        self._velocity = {}    # param id → velocity array

    def step(self, parameters: List[Tuple[np.ndarray, np.ndarray]]):
        for param, grad in parameters:
            pid = id(param)
            if pid not in self._velocity:
                self._velocity[pid] = np.zeros_like(param)

            v = self._velocity[pid]
            v  = self.momentum * v - self.lr * grad
            self._velocity[pid] = v
            param += v


class Adam:
    """
    Adam (Adaptive Moment Estimation).

    Maintains per-parameter:
        m = first moment  (mean of gradients)
        v = second moment (mean of squared gradients)

    Update rule:
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g^2
        m_hat = m / (1 - beta1^t)   ← bias correction
        v_hat = v / (1 - beta2^t)
        W = W - lr * m_hat / (sqrt(v_hat) + eps)

    Why Adam works well:
        - Adapts lr per parameter — rare features get larger updates
        - Momentum from first moment smooths updates
        - Second moment normalizes by gradient magnitude

    Default hyperparameters from the paper:
        lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8
    """

    def __init__(
        self,
        lr:    float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps:   float = 1e-8,
    ):
        self.lr    = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps
        self._m  = {}    # first moment
        self._v  = {}    # second moment
        self._t  = 0     # timestep

    def step(self, parameters: List[Tuple[np.ndarray, np.ndarray]]):
        self._t += 1
        for param, grad in parameters:
            pid = id(param)
            if pid not in self._m:
                self._m[pid] = np.zeros_like(param)
                self._v[pid] = np.zeros_like(param)

            m = self._m[pid]
            v = self._v[pid]

            # Update moments
            m = self.beta1 * m + (1 - self.beta1) * grad
            v = self.beta2 * v + (1 - self.beta2) * grad ** 2

            self._m[pid] = m
            self._v[pid] = v

            # Bias correction
            m_hat = m / (1 - self.beta1 ** self._t)
            v_hat = v / (1 - self.beta2 ** self._t)

            # Update parameter
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
