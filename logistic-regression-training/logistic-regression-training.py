import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    B, D = X.shape
    
    w = np.zeros((D,))
    b = np.zeros(1)
    for step in range(steps):
        pred = X @ w + b # (B, )
        prob = _sigmoid(pred) # (B, )

        loss = -np.mean(y * np.log(prob) + (1-y) * np.log(1.0 - prob))

        grad_w = X.T @ (prob - y) / B
        grad_b = np.mean(prob - y)

        w -= lr * grad_w
        b -= lr * grad_b

    return (w, b)
        