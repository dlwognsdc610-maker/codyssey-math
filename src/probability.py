"""Probability mass, densities, stable softmax and information measures."""
import numpy as np


def normal_pdf(x, mean=0., variance=1.):
    """Return Gaussian density with variance, not standard deviation."""
    if variance <= 0:
        raise ValueError('variance must be positive')
    return np.exp(-(np.asarray(x)-mean)**2/(2*variance))/np.sqrt(2*np.pi*variance)


def bernoulli_pmf(x, p):
    """Return Bernoulli probabilities for outcomes 0 and 1 (zero elsewhere)."""
    if not 0 <= p <= 1:
        raise ValueError('p must lie in [0,1]')
    x = np.asarray(x)
    return np.where(x == 1, p, np.where(x == 0, 1-p, 0.))


def softmax(z, axis=-1):
    """Normalize exponentials after subtracting their maximum for stability."""
    x = np.asarray(z, dtype=float)
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def entropy(p):
    """Return Shannon entropy (nats), using 0 log 0 = 0."""
    p = np.asarray(p, dtype=float)
    mask = p > 0
    return -float(np.sum(p[mask]*np.log(p[mask])))


def cross_entropy(p, q):
    """Return cross entropy H(p,q) in nats; nonzero p over zero q gives infinity."""
    p, q = np.broadcast_arrays(np.asarray(p, dtype=float), np.asarray(q, dtype=float))
    mask = p > 0
    if np.any(q[mask] <= 0):
        return float('inf')
    return -float(np.sum(p[mask]*np.log(q[mask])))


def kl_divergence(p, q):
    """Return D_KL(p||q) = H(p,q)-H(p) in nats."""
    return cross_entropy(p, q) - entropy(p)
