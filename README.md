# Neural Networks from First Principles

Building neural networks from scratch using **pure NumPy** — no PyTorch, no TensorFlow.

Every operation is explained step by step, with shape annotations, common mistakes, and gradient verification.

---

## What's Covered

| Notebook | Topics |
|---|---|
| `01_numpy_fundamentals` | Shapes, broadcasting rules, matrix multiplication, axis operations |
| `02_linear_layer` | Forward pass, backward pass, gradient checking, common shape mistakes |
| `03_activations` | ReLU, Sigmoid, Tanh, LeakyReLU — derivatives, vanishing gradients, dead neurons |
| `04_forward_backward` | Full trace through a 2-layer network — every shape printed at every step |
| `05_training_mlp` | Full training loop, optimizer comparison (SGD vs Momentum vs Adam), sklearn validation |

---

## Project Structure

```
nn-from-scratch/
├── src/
│   ├── layer.py        ← Linear layer: forward + backward
│   ├── activations.py  ← ReLU, Sigmoid, Tanh, LeakyReLU
│   ├── loss.py         ← MSE, CrossEntropy, BinaryCrossEntropy
│   ├── optimizer.py    ← SGD, SGD+Momentum, Adam
│   ├── nn.py           ← Full NeuralNetwork class
│   └── utils.py        ← Gradient checking, shape helpers, broadcasting explainer
├── notebooks/          ← Jupyter notebooks (import from src/)
├── tests/
│   └── test_gradients.py  ← Numerical gradient checking for all components
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
pytest tests/ -v
jupyter notebook notebooks/
```

---

## Key Equations

**Linear layer forward:** `output = X @ W.T + b`

**Gradients:**
```
dL/dW = dout.T @ X / N
dL/db = dout.sum(axis=0) / N
dL/dX = dout @ W
```

**Adam update:**
```
m = beta1 * m + (1 - beta1) * g
v = beta2 * v + (1 - beta2) * g²
W = W - lr * m_hat / (sqrt(v_hat) + eps)
```
