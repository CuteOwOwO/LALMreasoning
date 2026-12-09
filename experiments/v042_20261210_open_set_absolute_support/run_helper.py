import numpy as np


def distances(query, text):
    delta = query[:, :, None, None, :] - text[None, None, :, :, :]
    return np.median(np.einsum("...i,...i->...",delta,delta),axis=-1)

