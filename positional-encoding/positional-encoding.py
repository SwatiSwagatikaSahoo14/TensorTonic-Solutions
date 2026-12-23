import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    positions= np.arange(seq_len)[:, np.newaxis]
    #dimensions= np.arange(d_model)[np.newaxis, :]
    frequencies= 1 / (base ** (2 * np.arange((d_model + 1) // 2) / d_model))
    #angles= positions/ np.power(base, (2* (dimensions // 2)) / d_model)
    angles= positions * frequencies
    encoding= np.zeros((seq_len, d_model))
    encoding[:, 0::2] = np.sin(angles)
    #encoding[:, 1::2] = np.cos(angles[:, 1::2])
    encoding[:, 1::2] = np.cos(angles[:, :d_model // 2])

    return encoding
    # Write code here
    pass