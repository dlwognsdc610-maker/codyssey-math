"""Gradient methods using only explicit NumPy arithmetic."""
import numpy as np
import matplotlib.pyplot as plt


class VanillaGD:
    """Update parameters with x <- x - lr * grad."""
    def __init__(self, lr=0.1):
        """Set a positive learning rate."""
        if lr <= 0:
            raise ValueError('lr must be positive')
        self.lr = lr

    def step(self, x, grad):
        """Return the next parameter vector."""
        return np.asarray(x) - self.lr*np.asarray(grad)


class Momentum(VanillaGD):
    """Heavy-ball momentum: v <- beta*v+g, x <- x-lr*v."""
    def __init__(self, lr=0.1, beta=0.9):
        """Set learning rate and momentum, with fresh optimizer state."""
        super().__init__(lr)
        if not 0 <= beta < 1:
            raise ValueError('beta must be in [0,1)')
        self.beta = beta
        self.v = None

    def step(self, x, grad):
        """Accumulate gradient velocity and return the next vector."""
        g = np.asarray(grad, dtype=float)
        if self.v is None:
            self.v = np.zeros_like(g)
        self.v = self.beta*self.v + g
        return np.asarray(x) - self.lr*self.v


class Adam(VanillaGD):
    """Adam with first/second moment estimates and bias correction."""
    def __init__(self, lr=0.1, beta1=0.9, beta2=0.999, eps=1e-8):
        """Initialize hyperparameters and empty moment estimates."""
        super().__init__(lr)
        if not 0 <= beta1 < 1 or not 0 <= beta2 < 1 or eps <= 0:
            raise ValueError('invalid Adam parameters')
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, x, grad):
        """Compute bias-corrected adaptive update."""
        g = np.asarray(grad, dtype=float)
        if self.m is None:
            self.m, self.v = np.zeros_like(g), np.zeros_like(g)
        self.t += 1
        self.m = self.beta1*self.m + (1-self.beta1)*g
        self.v = self.beta2*self.v + (1-self.beta2)*g*g
        mh = self.m/(1-self.beta1**self.t)
        vh = self.v/(1-self.beta2**self.t)
        return np.asarray(x) - self.lr*mh/(np.sqrt(vh)+self.eps)


class Newton:
    """Newton update using explicit Hessian solve, not matrix inversion."""
    def __init__(self, hessian):
        """Accept a function mapping parameters to a Hessian."""
        self.hessian = hessian

    def step(self, x, grad):
        """Solve H delta = grad and return x - delta."""
        return np.asarray(x) - np.linalg.solve(self.hessian(x), grad)


def trajectory(optimizer, grad, start=(5., 5.), steps=100):
    """Return the complete optimization path, including its initial point."""
    x = np.array(start, dtype=float)
    path = [x.copy()]
    for _ in range(steps):
        x = optimizer.step(x, grad(x))
        path.append(x.copy())
    return np.array(path)


def first_hit(path, radius=.1):
    """Return first iteration within radius of zero, or None if never reached."""
    hits = np.flatnonzero(np.linalg.norm(path, axis=1) <= radius)
    return int(hits[0]) if len(hits) else None


def plot_paths(paths, curvature=1., ax=None, title='Optimization paths'):
    """Overlay optimizer paths on contour lines of x²+curvature*y²."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 5.5))
    limit = max(1.0, max(float(np.max(np.abs(p))) for p in paths.values()))*1.07
    xx, yy = np.meshgrid(np.linspace(-limit, limit, 180), np.linspace(-limit, limit, 180))
    vals = xx*xx + curvature*yy*yy
    levels = np.geomspace(max(1e-6, limit*limit/1e4), float(vals.max()), 18)
    ax.contour(xx, yy, vals, levels=levels, cmap='Greys', alpha=.6)
    for label, p in paths.items():
        ax.plot(p[:, 0], p[:, 1], '.--', lw=1.2, ms=3, label=label)
        ax.scatter(*p[-1], marker='x', s=35)
    ax.scatter(0, 0, color='black', marker='+', s=45)
    ax.set(title=title, xlabel='x', ylabel='y', aspect='equal')
    ax.legend(fontsize=8)
    return ax
