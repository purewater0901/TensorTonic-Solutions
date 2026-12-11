import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    y_true = np.array(y_true) # (B, )
    y_pred = np.array(y_pred) # (B, D)
    B = len(y_true)

    p = y_pred[np.arange(B), y_true]
    loss = -np.mean(np.log(p))

    return loss

    