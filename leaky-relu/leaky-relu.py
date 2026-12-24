import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    """
    Returns elementwise Leaky ReLU values as a NumPy array matching the input shape.
    """
    # Write code here
    result= np.asarray(x, dtype=float)
    np.multiply(result, alpha, out=result, where=result<0)
    #result[result<0] *= alpha
    return result
    #return np.where(x>0, x, alpha * x)
