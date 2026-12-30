"""Generate every PNG and a machine-readable summary of numerical checks."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.linear_algebra import (rotation, scaling, shear, plot_transform, area_check,
                                power_iteration, synthetic_image, plot_svd, compress_image, restore_image)
from src.calculus import derivative, gradient, quadratic, plot_gradient
from src.optimizer import VanillaGD, Momentum, Adam, Newton, trajectory, first_hit, plot_paths
from src.probability import normal_pdf, bernoulli_pmf, softmax, entropy, cross_entropy, kl_divergence

OUT = Path(__file__).resolve().parent / 'outputs'


def save(fig, name):
    """Save a reproducible PNG and close the Matplotlib figure."""
    fig.tight_layout()
    fig.savefig(OUT/name, dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    """Run all experiments with a fixed seed and assert required thresholds."""
    np.random.seed(42)
    OUT.mkdir(exist_ok=True)
    results = {}
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1))
    transforms = {'rotation_45': rotation(np.pi/4), 'scaling_2_0.5': scaling(), 'shear_1': shear(1)}
    results['area'] = {}
    for ax, (name, A) in zip(axes, transforms.items()):
        plot_transform(A, name, ax)
        d, ratio, error = area_check(A)
        assert error <= .01
        results['area'][name] = {'det': float(d), 'ratio': float(ratio), 'relative_error': float(error)}
    save(fig, '01_matrix_transforms.png')
    A = np.array([[4., 1.], [1., 3.]])
    eigenvalue, eigenvector, iters = power_iteration(A)
    # eig is used ONLY to verify the independently computed power iteration.
    eigvals, eigvecs = np.linalg.eig(A)
    idx = np.argmax(np.abs(eigvals))
    if eigenvector @ eigvecs[:, idx] < 0:
        eigenvector = -eigenvector
    error = abs(eigenvalue-eigvals[idx])/abs(eigvals[idx])
    assert error < .05
    results['power_iteration'] = {'lambda': eigenvalue, 'vector': eigenvector.tolist(),
        'iterations': iters, 'numpy_eig': float(eigvals[idx]), 'relative_error': float(error)}
    # A 128x128 procedural image is used to permit actual rank 100.
    image = synthetic_image(128)
    save(plot_svd(image), '02_svd_ranks.png')
    results['svd'] = {}
    for k in (10, 50, 100):
        factors = compress_image(image, k)
        reconstructed = restore_image(factors)
        results['svd'][str(k)] = {'effective_rank': len(factors[1]),
            'rmse': float(np.sqrt(np.mean((image-reconstructed)**2))),
            'storage_ratio': sum(p.size for p in factors)/image.size}
    # Also show the 64x64 recommended example; rank 100 clips to 64.
    save(plot_svd(synthetic_image(64)), '03_svd_64_clipped.png')
    measured = derivative(lambda x: x*x, 3.)
    assert abs(measured-6.) < 1e-4
    test_points = np.array([[-1.6,.8],[.7,1.3],[1.4,-.9],[-.7,-1.5]])
    inner = []
    for p in test_points:
        g = gradient(quadratic, p)
        tangent = np.array([-p[1], p[0]])
        inner.append(float(g @ tangent))
        assert abs(inner[-1]) < 1e-7
    results['calculus'] = {'derivative_at_3': measured, 'absolute_error': abs(measured-6),
                           'gradient_tangent_dot_products': inner}
    save(plot_gradient(test_points), '04_gradient.png')
    g = lambda x: 2*x
    gd = trajectory(VanillaGD(.1), g, steps=100)
    mom = trajectory(Momentum(.1,.9), g, steps=100)
    adam = trajectory(Adam(.1),g,steps=100)
    newton = trajectory(Newton(lambda x: 2*np.eye(2)),g,steps=100)
    assert np.linalg.norm(gd[-1]) <= .1
    fig, ax = plt.subplots(figsize=(7, 6))
    plot_paths({'Vanilla GD':gd,'Momentum beta=0.9':mom,'Adam':adam,'Newton':newton},
               ax=ax, title='Isotropic f=x²+y², lr=0.1')
    save(fig, '05_optimizer_quadratic.png')
    fig, axes = plt.subplots(1,3,figsize=(14,4.5))
    for ax, lr in zip(axes,[.5,1.,1.1]):
        path = trajectory(VanillaGD(lr),g,steps=18)
        plot_paths({f'GD lr={lr}':path},ax=ax,title=f'lr={lr}: '+('one step' if lr==.5 else 'oscillation' if lr==1. else 'divergence'))
    save(fig, '06_learning_rate.png')
    results['quadratic'] = {name: {'last': path[-1].tolist(), 'first_hit':first_hit(path)} for name,path in
                            [('vanilla',gd),('momentum',mom),('adam',adam),('newton',newton)]}
    results['learning_rate'] = {str(lr): float(np.linalg.norm(trajectory(VanillaGD(lr),g,steps=18)[-1])) for lr in (.5,1.,1.1)}
    assert results['learning_rate']['1.1'] > np.linalg.norm(gd[0])
    ge = lambda x: 2*np.array([1.,10.])*x
    gd_e = trajectory(VanillaGD(.01),ge,steps=250)
    mo_e = trajectory(Momentum(.01,.9),ge,steps=250)
    ad_e = trajectory(Adam(.01),ge,steps=250)
    nw_e = trajectory(Newton(lambda x: 2*np.diag([1.,10.])),ge,steps=250)
    fig, ax = plt.subplots(figsize=(7,6))
    plot_paths({'Vanilla GD':gd_e,'Momentum beta=0.9':mo_e},curvature=10,ax=ax,
               title='Anisotropic f=x²+10y², lr=0.01')
    save(fig,'07_optimizer_elliptic.png')
    fig, ax = plt.subplots(figsize=(7,4.5))
    for name,p in [('GD',gd_e),('Momentum',mo_e),('Adam',ad_e),('Newton',nw_e)]:
        loss=p[:,0]**2+10*p[:,1]**2
        ax.semilogy(np.maximum(loss,1e-20),label=name)
    ax.set(title='Anisotropic objective vs iteration',xlabel='Iteration',ylabel='Loss (log scale)')
    ax.legend()
    save(fig,'08_optimizer_loss.png')
    results['elliptic']={name:{'last':p[-1].tolist(),'first_hit':first_hit(p)} for name,p in
                         [('vanilla',gd_e),('momentum',mo_e),('adam',ad_e),('newton',nw_e)]}
    assert first_hit(mo_e)<first_hit(gd_e)
    xs=np.linspace(-4,5,600)
    fig,ax=plt.subplots(figsize=(7,4.5))
    ax.plot(xs,normal_pdf(xs,0,1),label='N(0,1)')
    ax.plot(xs,normal_pdf(xs,2,.5),label='N(2,0.5)')
    ax.set(title='Normal PDFs (second parameter is variance)',xlabel='x',ylabel='Density')
    ax.legend()
    save(fig,'09_normal_pdf.png')
    fig,ax=plt.subplots(figsize=(6,4.5)); k=np.array([0,1])
    ax.bar(k-.17,bernoulli_pmf(k,.3),width=.34,label='B(0.3)')
    ax.bar(k+.17,bernoulli_pmf(k,.7),width=.34,label='B(0.7)')
    ax.set(xticks=k,ylim=(0,1),title='Bernoulli PMF',xlabel='Outcome',ylabel='Probability')
    ax.legend()
    save(fig,'10_bernoulli_pmf.png')
    s=softmax([1000,1001,1002])
    assert abs(s.sum()-1) < 1e-6
    p=np.array([.3,.7]);q=np.array([.6,.4])
    results['probability']={'softmax':s.tolist(),'sum':float(s.sum()),'entropy':entropy(p),
        'cross_entropy':cross_entropy(p,q),'kl':kl_divergence(p,q)}
    (OUT/'results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    print('All numerical checks passed.')
    print(json.dumps(results,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
