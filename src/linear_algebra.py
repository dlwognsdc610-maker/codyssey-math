"""Linear maps, area, dominant eigenpairs and truncated SVD."""
import numpy as np
import matplotlib.pyplot as plt


def rotation(theta):
    """Return the counterclockwise 2-D rotation matrix."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def scaling(sx=2.0, sy=0.5):
    """Return a diagonal scaling matrix."""
    return np.diag([sx, sy])


def shear(k):
    """Return the horizontal shear matrix x' = x + k*y."""
    return np.array([[1.0, k], [0.0, 1.0]])


def unit_circle(n=100):
    """Return n points on a unit circle as an (n, 2) array."""
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    return np.column_stack([np.cos(t), np.sin(t)])


def polygon_area(points):
    """Compute polygon area by the shoelace formula."""
    p = np.asarray(points, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2


def area_check(A, n=100):
    """Compare measured area ratio with |det(A)| using the same polygon."""
    p = unit_circle(n)
    measured = polygon_area(p @ np.asarray(A).T) / polygon_area(p)
    determinant = np.linalg.det(A)
    expected = abs(determinant)
    error = abs(measured - expected) / expected if expected else abs(measured)
    return determinant, measured, error


def plot_transform(A, title, ax=None):
    """Overlay an original and transformed circle, with equal axis scales."""
    if ax is None:
        _, ax = plt.subplots()
    p = unit_circle()
    p = np.vstack([p, p[:1]])
    q = p @ np.asarray(A).T
    det, ratio, error = area_check(A)
    ax.plot(p[:, 0], p[:, 1], color='tab:blue', label='Original')
    ax.plot(q[:, 0], q[:, 1], color='tab:red', label='Transformed')
    ax.set(title=f'{title}\ndet={det:.3f}, area ratio={ratio:.3f}, error={error:.2%}',
           xlabel='x', ylabel='y', aspect='equal')
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    return ax


def power_iteration(A, tol=1e-10, max_iter=10000, seed=42):
    """Estimate a simple dominant-magnitude eigenpair via normalized iterations.

    Assumes a real square matrix with one strictly dominant eigenvalue and
    an initial vector having a nonzero component in its eigendirection.
    Returns (Rayleigh quotient, normalized eigenvector, iterations).
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError('A must be a nonempty square matrix')
    if tol <= 0 or max_iter <= 0:
        raise ValueError('tol and max_iter must be positive')
    v = np.random.default_rng(seed).normal(size=A.shape[0])
    v /= np.linalg.norm(v)
    for iteration in range(1, max_iter+1):
        w = A @ v
        norm = np.linalg.norm(w)
        if norm == 0:
            if np.linalg.norm(A) == 0:
                return 0.0, v, iteration
            raise ValueError('initial direction reached the null space')
        v = w/norm
        eig = float(v @ A @ v)
        if np.linalg.norm(A @ v - eig*v) <= tol * max(1.0, abs(eig)):
            return eig, v, iteration
    raise RuntimeError('power iteration did not converge')


def compress_image(image, k):
    """Return truncated SVD factors (U, singular values, Vt), clipping k to rank capacity."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or min(image.shape) == 0 or k < 1:
        raise ValueError('nonempty grayscale matrix and positive k required')
    U, s, Vt = np.linalg.svd(image, full_matrices=False)
    k = min(int(k), len(s))
    return U[:, :k], s[:k], Vt[:k, :]


def restore_image(factors):
    """Reconstruct a matrix from truncated SVD factors: U diag(s) Vt."""
    U, s, Vt = factors
    return (U * s) @ Vt


def synthetic_image(size=128, seed=42):
    """Create a deterministic grayscale image with geometric features and texture."""
    y, x = np.mgrid[-1:1:complex(size), -1:1:complex(size)]
    rng = np.random.default_rng(seed)
    a = .20 + .35*np.exp(-7*((x+.32)**2 + (y-.1)**2))
    a += .26*(np.sin(18*x+5*y)*np.cos(14*y) > .25)
    a += .18*((x-.3)**2+(y+.35)**2 < .16)
    a += .10*np.exp(-35*(y-x*.55)**2)
    a += .045*rng.normal(size=(size, size))
    return np.clip(a, 0, 1)


def plot_svd(image, ranks=(10, 50, 100)):
    """Compare original and rank-k reconstructions, reporting RMSE and storage ratio."""
    fig, axes = plt.subplots(1, len(ranks)+1, figsize=(3.1*(len(ranks)+1), 3.4))
    axes[0].imshow(image, cmap='gray', vmin=0, vmax=1)
    axes[0].set_title(f'Original {image.shape[0]}x{image.shape[1]}')
    axes[0].axis('off')
    for ax, k in zip(axes[1:], ranks):
        factors = compress_image(image, k)
        result = restore_image(factors)
        rmse = np.sqrt(np.mean((image-result)**2))
        storage = sum(part.size for part in factors)
        ax.imshow(result, cmap='gray', vmin=0, vmax=1)
        ax.set_title(f'k={k} (effective {len(factors[1])})\nRMSE={rmse:.4f}\n storage={storage/image.size:.1%}')
        ax.axis('off')
    fig.tight_layout()
    return fig
