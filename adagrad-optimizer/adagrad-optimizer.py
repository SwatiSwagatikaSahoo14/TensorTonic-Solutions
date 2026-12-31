import numpy as np

def adagrad_step(w: list, g: list, G: list, lr: float = 0.01, eps: float = 1e-8) -> dict:
    """
    Returns a dictionary with new_w and new_G.
    """
    # Write code here
    w= np.array(w, dtype= float)
    g= np.array(g, dtype= float)
    G= np.array(G, dtype= float)

    G_new= G + g ** 2

    w_new= w - lr * g / (np.sqrt(G_new + eps))

    return {
        "new_w": w_new,
        "new_G": G_new
    }