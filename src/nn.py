"""
nn.py — Full Neural Network class from scratch.

Chains together layers and activations.
Handles forward pass, backward pass, and training loop.
"""

import numpy as np
from typing import List, Any


class NeuralNetwork:
    """
    A simple multi-layer neural network.

    Usage:
        from layer import Linear
        from activations import ReLU
        from loss import CrossEntropyLoss
        from optimizer import Adam

        model = NeuralNetwork([
            Linear(784, 128),
            ReLU(),
            Linear(128, 64),
            ReLU(),
            Linear(64, 10),
        ])

        loss_fn = CrossEntropyLoss()
        opt     = Adam(lr=0.001)

        for X_batch, y_batch in batches:
            logits = model.forward(X_batch)
            loss   = loss_fn.forward(logits, y_batch)
            dout   = loss_fn.backward()
            model.backward(dout)
            opt.step(model.parameters())
    """

    def __init__(self, layers: List[Any]):
        self.layers = layers

    def forward(self, X: np.ndarray) -> np.ndarray:
        """Pass input through all layers in order."""
        out = X
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """
        Pass gradient backward through all layers in reverse order.
        Each layer's backward() updates its own gradients internally.
        """
        grad = dout
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self):
        """
        Collect all (param, grad) tuples from all layers.
        Activation layers have no parameters — they return [].
        """
        params = []
        for layer in self.layers:
            if hasattr(layer, 'parameters'):
                params.extend(layer.parameters())
        return params

    def train(
        self,
        X: np.ndarray,
        y: np.ndarray,
        loss_fn,
        optimizer,
        n_epochs:   int   = 100,
        batch_size: int   = 32,
        verbose:    bool  = True,
        print_every: int  = 10,
    ) -> List[float]:
        """
        Full training loop with mini-batch gradient descent.

        Returns list of loss values per epoch.
        """
        N = X.shape[0]
        loss_history = []

        for epoch in range(n_epochs):
            # Shuffle data each epoch
            idx = np.random.permutation(N)
            X_shuf, y_shuf = X[idx], y[idx]

            epoch_loss = 0.0
            n_batches  = 0

            for start in range(0, N, batch_size):
                X_batch = X_shuf[start : start + batch_size]
                y_batch = y_shuf[start : start + batch_size]

                # Forward
                logits = self.forward(X_batch)
                loss   = loss_fn.forward(logits, y_batch)

                # Backward
                dout = loss_fn.backward()
                self.backward(dout)

                # Update
                optimizer.step(self.parameters())

                epoch_loss += loss
                n_batches  += 1

            avg_loss = epoch_loss / n_batches
            loss_history.append(avg_loss)

            if verbose and (epoch + 1) % print_every == 0:
                print(f"Epoch {epoch+1:4d}/{n_epochs} | Loss: {avg_loss:.4f}")

        return loss_history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class indices."""
        logits = self.forward(X)
        return logits.argmax(axis=1)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Return accuracy."""
        return float(np.mean(self.predict(X) == y))

    def __repr__(self):
        lines = ["NeuralNetwork("]
        for i, layer in enumerate(self.layers):
            lines.append(f"  ({i}): {layer}")
        lines.append(")")
        return "\n".join(lines)
