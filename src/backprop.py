"""Explicit two-layer sigmoid network and BCE gradient."""
import numpy as np


def sigmoid(z):
    """Evaluate the logistic sigmoid with a stable positive/negative split."""
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0., -z))


def forward(x, W1, b1, W2, b2):
    """Return intermediates z1, a1, z2 and y_pred for column-oriented W1."""
    z1 = W1 @ x + b1
    a1 = sigmoid(z1)
    z2 = W2 @ a1 + b2
    y_pred = sigmoid(z2)
    return z1, a1, z2, y_pred


def bce_from_logit(z, y):
    """Compute BCE in logit space: log(1+exp(z))-y*z."""
    return np.logaddexp(0., z) - y*z


def backward(x, W1, b1, W2, b2, y):
    """Apply the chain rule for BCE and sigmoid, returning every derivative."""
    z1, a1, z2, y_pred = forward(x, W1, b1, W2, b2)
    d_y = -y/y_pred + (1-y)/(1-y_pred)
    d_z2 = y_pred - y
    d_W2 = d_z2*a1
    d_a1 = d_z2*W2
    d_z1 = d_a1*a1*(1-a1)
    d_W1 = np.outer(d_z1, x)
    return dict(d_y=d_y, d_z2=d_z2, d_W2=d_W2, d_a1=d_a1, d_z1=d_z1,
                d_W1=d_W1, d_b1=d_z1, d_b2=d_z2)
