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
    X = np.insert(X, 0,1, axis = 1)
    weights = np.zeros(X.shape[1])
    for i in range(steps):
        y_hat = _sigmoid(np.dot(X, weights))
        weights = weights + lr*(np.dot((y-y_hat), X)/X.shape[0])

    return weights[1:],weights[0]
        
