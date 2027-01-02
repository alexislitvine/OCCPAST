"""Top-choice logistic calibration for validation reports."""
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def fit_confidence(x, truth):
    """Damped Newton fit on an intercept and top-score logit."""
    b = np.zeros(2, dtype=float)
    y = np.asarray(truth, dtype=float)
    def objective(v):
        z = x @ v
        return np.logaddexp(0., (1. - 2. * y) * z).mean() + 5e-9 * (v @ v)
    for _ in range(60):
        q = sigmoid(x @ b)
        grad = x.T @ (q - y) / len(x) + 1e-8 * b
        if np.linalg.norm(grad, ord=np.inf) < 1e-8:
            return b
        h = x.T @ (x * (q * (1. - q))[:, None]) / len(x) + np.eye(2) * 1e-8
        step = np.linalg.solve(h, grad)
        prior = objective(b)
        scale = 1.
        while objective(b - scale * step) > prior - 1e-4 * scale * (grad @ step):
            scale *= .5
            if scale < 1e-10:
                raise ArithmeticError("Calibration line search failed")
        b -= scale * step
    raise ArithmeticError("Calibration did not converge")
