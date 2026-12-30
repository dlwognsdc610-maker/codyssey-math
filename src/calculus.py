"""Central differences and numerical gradients."""
import numpy as np
import matplotlib.pyplot as plt


def derivative(f, x, h=1e-5):
    """Approximate f'(x) with (f(x+h)-f(x-h))/(2h)."""
    if h <= 0:
        raise ValueError('h must be positive')
    return (f(x+h)-f(x-h))/(2*h)


def gradient(f, point, h=1e-5):
    """Approximate each partial derivative using centered coordinate perturbations."""
    if h <= 0:
        raise ValueError('h must be positive')
    x = np.asarray(point, dtype=float)
    result = np.zeros_like(x)
    for idx in range(x.size):
        e = np.zeros_like(x)
        e.flat[idx] = h
        result.flat[idx] = (f(x+e)-f(x-e))/(2*h)
    return result


def quadratic(point):
    """Compute f(x,y)=x²+y²."""
    return float(np.dot(point, point))


def plot_gradient(points=None):
    """Plot circular level sets, true gradient arrows, and local tangent lines."""
    if points is None:
        points = np.array([[-1.6, .8], [.7, 1.3], [1.4, -.9], [-.7, -1.5]])
    x, y = np.meshgrid(np.linspace(-3, 3, 151), np.linspace(-3, 3, 151))
    fig, ax = plt.subplots(figsize=(6.5, 6))
    cs = ax.contour(x, y, x*x+y*y, levels=[.5, 1, 2, 3, 4, 5, 6, 8], cmap='viridis')
    ax.clabel(cs, fontsize=8)
    for p in np.asarray(points):
        g = gradient(quadratic, p)
        if np.linalg.norm(g) == 0:
            continue
        tangent = np.array([-g[1], g[0]]) / np.linalg.norm(g)
        line = np.vstack([p-.4*tangent, p+.4*tangent])
        ax.plot(line[:, 0], line[:, 1], color='gray', lw=1.5)
        ax.quiver(*p, *(.22*g), angles='xy', scale_units='xy', scale=1, color='tab:red')
        ax.scatter(*p, color='black', s=15)
    ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect='equal', title='Gradient normal to level sets',
           xlabel='x', ylabel='y')
    fig.tight_layout()
    return fig
