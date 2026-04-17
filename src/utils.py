"""
utils.py — Utility functions for debugging neural networks.

Most important: numerical gradient checking.
This is how you verify your backward pass is correct.
"""

import numpy as np
from typing import Callable


def numerical_gradient(
    fn:     Callable,
    x:      np.ndarray,
    h:      float = 1e-5,
) -> np.ndarray:
    """
    Compute numerical gradient via centered finite differences.

    f'(x) ≈ [f(x+h) - f(x-h)] / (2h)

    This is O(2 * numel(x)) forward passes — only use for small tensors.
    Use for verifying analytical gradients in backward passes.

    Args:
        fn: function that takes x and returns a scalar
        x:  input array to differentiate w.r.t.
        h:  step size (1e-5 is a good default)

    Returns:
        grad: numerical gradient, same shape as x
    """
    grad   = np.zeros_like(x, dtype=float)
    x_flat = x.ravel()

    for i in range(len(x_flat)):
        orig = x_flat[i]

        x_flat[i] = orig + h
        fwd = fn(x.copy())

        x_flat[i] = orig - h
        bwd = fn(x.copy())

        x_flat[i] = orig
        grad.ravel()[i] = (fwd - bwd) / (2 * h)

    return grad


def gradient_check(
    analytical: np.ndarray,
    numerical:  np.ndarray,
    name:       str   = "gradient",
    tol:        float = 1e-5,
) -> bool:
    """
    Compare analytical vs numerical gradient.

    Uses relative error:
        rel_error = |analytical - numerical| / (|analytical| + |numerical| + eps)

    Typical values:
        < 1e-7: perfect
        1e-5:   usually fine
        1e-3:   suspicious
        > 1e-2: something is wrong

    Returns True if check passes.
    """
    diff      = np.abs(analytical - numerical)
    magnitude = np.abs(analytical) + np.abs(numerical) + 1e-12
    rel_error = (diff / magnitude).max()

    status = "PASS ✓" if rel_error < tol else "FAIL ✗"
    print(f"Gradient check [{name}]: max rel error = {rel_error:.2e}  {status}")
    return rel_error < tol


def print_shapes(**kwargs):
    """
    Print shapes of multiple tensors. Useful for debugging.

    Usage:
        print_shapes(X=X, W=W, out=out)
    """
    for name, arr in kwargs.items():
        arr = np.array(arr)
        print(f"  {name:15s}: shape={arr.shape}  dtype={arr.dtype}")


def check_broadcasting(a: np.ndarray, b: np.ndarray):
    """
    Print what numpy will do when you add/multiply a and b.
    Shows broadcasting rules step by step.
    """
    print(f"Shape A: {a.shape}")
    print(f"Shape B: {b.shape}")

    try:
        result = np.broadcast_shapes(a.shape, b.shape)
        print(f"Result:  {result}  ← broadcast output shape")
        print()

        # Explain the rules
        a_shape = list(a.shape)
        b_shape = list(b.shape)

        # Pad shorter shape with 1s on the left
        while len(a_shape) < len(b_shape):
            a_shape.insert(0, 1)
        while len(b_shape) < len(a_shape):
            b_shape.insert(0, 1)

        print("Broadcasting step by step:")
        for i, (da, db) in enumerate(zip(a_shape, b_shape)):
            if da == db:
                print(f"  dim {i}: {da} == {db}  → {da}  (same, no broadcast)")
            elif da == 1:
                print(f"  dim {i}: {da} → {db}    (A broadcast to match B)")
            elif db == 1:
                print(f"  dim {i}: {da} ← {db}    (B broadcast to match A)")
            else:
                print(f"  dim {i}: {da} vs {db}   ERROR: incompatible!")

    except ValueError as e:
        print(f"Cannot broadcast: {e}")


def init_weights(shape: tuple, method: str = 'he') -> np.ndarray:
    """
    Weight initialization strategies.

    'zeros'  → all zeros (bad: symmetric, all neurons learn same thing)
    'random' → random normal (bad for deep nets: variance grows with depth)
    'xavier' → scale by sqrt(1/fan_in) — good for Tanh/Sigmoid
    'he'     → scale by sqrt(2/fan_in) — good for ReLU
    """
    fan_in = shape[0] if len(shape) > 1 else shape[0]

    if method == 'zeros':
        return np.zeros(shape)
    elif method == 'random':
        return np.random.randn(*shape) * 0.01
    elif method == 'xavier':
        return np.random.randn(*shape) * np.sqrt(1.0 / fan_in)
    elif method == 'he':
        return np.random.randn(*shape) * np.sqrt(2.0 / fan_in)
    else:
        raise ValueError(f"Unknown init method: {method}")
