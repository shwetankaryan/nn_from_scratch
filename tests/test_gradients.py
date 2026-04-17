"""
tests/test_gradients.py — Verify all backward passes are correct.

For each layer/activation/loss:
    1. Compute analytical gradient (our backward() implementation)
    2. Compute numerical gradient (finite differences)
    3. Compare — should match to ~1e-5
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import numpy as np
import pytest

from layer import Linear
from activations import ReLU, Sigmoid, Tanh, LeakyReLU
from loss import MSELoss, CrossEntropyLoss
from utils import numerical_gradient, gradient_check


np.random.seed(42)


# ─────────────────────────────────────────────
# LINEAR LAYER
# ─────────────────────────────────────────────

class TestLinearGradients:

    def test_dW_gradient(self):
        layer = Linear(4, 3)
        X     = np.random.randn(5, 4)

        def fn(w):
            layer.W = w.reshape(3, 4)
            out = layer.forward(X)
            return out.sum()

        layer.forward(X)
        dout = np.ones((5, 3))
        layer.backward(dout)

        num_grad = numerical_gradient(fn, layer.W.copy())
        assert gradient_check(layer.dW, num_grad, "Linear dW")

    def test_dX_gradient(self):
        layer = Linear(4, 3)
        X     = np.random.randn(5, 4)

        def fn(x):
            out = layer.forward(x)
            return out.sum()

        layer.forward(X)
        dout = np.ones((5, 3))
        dX   = layer.backward(dout)

        num_grad = numerical_gradient(fn, X.copy())
        assert gradient_check(dX, num_grad, "Linear dX")

    def test_output_shape(self):
        layer = Linear(10, 5)
        X     = np.random.randn(8, 10)
        out   = layer.forward(X)
        assert out.shape == (8, 5), f"Expected (8,5), got {out.shape}"

    def test_backward_shape(self):
        layer = Linear(10, 5)
        X     = np.random.randn(8, 10)
        layer.forward(X)
        dX = layer.backward(np.ones((8, 5)))
        assert dX.shape == (8, 10)


# ─────────────────────────────────────────────
# ACTIVATIONS
# ─────────────────────────────────────────────

class TestActivationGradients:

    def _check_activation(self, activation, name):
        x    = np.random.randn(4, 6)
        dout = np.random.randn(4, 6)

        activation.forward(x)
        analytical = activation.backward(dout)

        def fn(xi):
            return (activation.forward(xi) * dout).sum()

        numerical = numerical_gradient(fn, x.copy())
        return gradient_check(analytical, numerical, name)

    def test_relu(self):
        assert self._check_activation(ReLU(), "ReLU")

    def test_sigmoid(self):
        assert self._check_activation(Sigmoid(), "Sigmoid")

    def test_tanh(self):
        assert self._check_activation(Tanh(), "Tanh")

    def test_leaky_relu(self):
        assert self._check_activation(LeakyReLU(0.01), "LeakyReLU")

    def test_relu_dead_neuron(self):
        """Negative inputs should have zero gradient in ReLU."""
        relu = ReLU()
        x    = np.array([[-1.0, -2.0, 3.0]])
        relu.forward(x)
        dout = np.ones_like(x)
        dx   = relu.backward(dout)
        assert dx[0, 0] == 0.0  # negative input → zero gradient
        assert dx[0, 1] == 0.0
        assert dx[0, 2] == 1.0  # positive input → gradient passes through


# ─────────────────────────────────────────────
# LOSS FUNCTIONS
# ─────────────────────────────────────────────

class TestLossGradients:

    def test_mse_gradient(self):
        loss_fn = MSELoss()
        y_pred  = np.random.randn(8, 1)
        y_true  = np.random.randn(8, 1)

        loss_fn.forward(y_pred, y_true)
        analytical = loss_fn.backward()

        def fn(yp):
            return loss_fn.forward(yp, y_true)

        numerical = numerical_gradient(fn, y_pred.copy())
        assert gradient_check(analytical, numerical, "MSE")

    def test_cross_entropy_gradient(self):
        loss_fn = CrossEntropyLoss()
        logits  = np.random.randn(10, 4)
        y_true  = np.random.randint(0, 4, size=10)

        loss_fn.forward(logits, y_true)
        analytical = loss_fn.backward()

        def fn(lg):
            return loss_fn.forward(lg, y_true)

        numerical = numerical_gradient(fn, logits.copy())
        assert gradient_check(analytical, numerical, "CrossEntropy")

    def test_mse_zero_for_perfect_prediction(self):
        loss_fn = MSELoss()
        y       = np.array([[1.0], [2.0], [3.0]])
        assert loss_fn.forward(y, y) == pytest.approx(0.0)

    def test_cross_entropy_positive(self):
        loss_fn = CrossEntropyLoss()
        logits  = np.random.randn(5, 3)
        y_true  = np.array([0, 1, 2, 0, 1])
        loss    = loss_fn.forward(logits, y_true)
        assert loss > 0


# ─────────────────────────────────────────────
# FULL NETWORK
# ─────────────────────────────────────────────

class TestFullNetwork:

    def test_loss_decreases_after_training(self):
        from nn import NeuralNetwork
        from optimizer import Adam

        np.random.seed(0)
        X = np.random.randn(100, 4)
        y = np.random.randint(0, 3, size=100)

        model   = NeuralNetwork([Linear(4, 8), ReLU(), Linear(8, 3)])
        loss_fn = CrossEntropyLoss()
        opt     = Adam(lr=0.01)

        # Loss before training
        logits     = model.forward(X)
        loss_start = loss_fn.forward(logits, y)

        # Train for a few steps
        model.train(X, y, loss_fn, opt, n_epochs=20,
                    batch_size=32, verbose=False)

        logits   = model.forward(X)
        loss_end = loss_fn.forward(logits, y)

        assert loss_end < loss_start, \
            f"Loss should decrease: {loss_start:.4f} → {loss_end:.4f}"
