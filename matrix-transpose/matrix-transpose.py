import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here

    # return A.T
    transposed = [list(row) for row in zip(*A)]
    return transposed
