"""Independent numerical checks for required and optional features."""
import numpy as np
from src.linear_algebra import rotation,scaling,shear,area_check,power_iteration,compress_image,restore_image,synthetic_image
from src.calculus import derivative,gradient,quadratic
from src.backprop import forward,backward,bce_from_logit
from src.optimizer import VanillaGD,Momentum,Adam,Newton,trajectory,first_hit
from src.probability import normal_pdf,bernoulli_pmf,softmax,entropy,cross_entropy,kl_divergence


def test_area_and_rotation():
    """Verify determinants, area ratios, and orthogonal rotation."""
    R=rotation(np.pi/4)
    assert np.allclose(R.T@R,np.eye(2))
    for A in (R,scaling(),shear(1.7)):
        d,m,e=area_check(A)
        assert np.isclose(m,abs(d),rtol=.01)
        assert e<.01


def test_dom_eigen():
    """Compare power iteration with a NumPy eig verification and residual."""
    A=np.array([[4.,1.],[1.,3.]])
    lam,v,_=power_iteration(A)
    eig=np.linalg.eig(A)[0]
    expected=eig[np.argmax(np.abs(eig))]
    assert abs(lam-expected)/abs(expected)<.05
    assert np.linalg.norm(A@v-lam*v)<1e-8


def test_svd():
    """Confirm monotone reconstruction error and correct rank clipping."""
    im=synthetic_image(128)
    losses=[]
    for k in (10,50,100):
        f=compress_image(im,k)
        assert f[1].shape==(k,)
        losses.append(np.linalg.norm(restore_image(f)-im))
    assert losses[0]>=losses[1]>=losses[2]
    small=synthetic_image(64)
    assert np.allclose(restore_image(compress_image(small,100)),small)


def test_central_diffs():
    """Verify derivative, gradient, and zero tangent dot product."""
    assert abs(derivative(lambda x:x*x,3.)-6)<1e-4
    x=np.array([1.4,-.9])
    g=gradient(quadratic,x)
    assert np.allclose(g,2*x,atol=1e-7)
    assert abs(g@np.array([-x[1],x[0]]))<1e-7


def test_backprop():
    """Check all requested values and an independent finite-difference gradient."""
    x=np.array([1.,0.]); w1=np.array([[.1,.2],[.3,.4]])
    b1=np.zeros(2);w2=np.array([.5,.6]); b2=0.; y=1.
    z1,a1,z2,p=forward(x,w1,b1,w2,b2)
    assert np.allclose(z1,[.1,.3])
    assert np.allclose(np.round(a1,4),[.5250,.5744])
    assert np.round(z2,4)==.6072
    assert np.round(p,4)==.6473
    g=backward(x,w1,b1,w2,b2,y)
    expected={'d_y':-1.5449,'d_z2':-.3527,'d_W2':[-.1852,-.2026],
              'd_a1':[-.1764,-.2116],'d_z1':[-.0440,-.0517],
              'd_W1':[[-.0440,0],[-.0517,0]]}
    for k,v in expected.items():
        assert np.allclose(np.round(g[k],4),v)
    loss=lambda w: bce_from_logit(forward(x,w,b1,w2,b2)[2],y)
    assert np.allclose(gradient(loss,w1),g['d_W1'],atol=1e-8)
    loss2=lambda w: bce_from_logit(forward(x,w1,b1,w,b2)[2],y)
    assert np.allclose(gradient(loss2,w2),g['d_W2'],atol=1e-8)


def test_optimizer():
    """Validate GD stability region and momentum benefit on an ellipse."""
    g=lambda x:2*x
    assert np.linalg.norm(trajectory(VanillaGD(.1),g)[-1])<.1
    assert np.allclose(trajectory(VanillaGD(.5),g,steps=1)[-1],0)
    path=trajectory(VanillaGD(1.1),g,steps=12)
    assert np.isclose(np.linalg.norm(path[-1])/np.linalg.norm(path[0]),1.2**12)
    ge=lambda x:2*np.array([1.,10.])*x
    assert first_hit(trajectory(Momentum(.01),ge,steps=250)) < first_hit(trajectory(VanillaGD(.01),ge,steps=250))
    assert first_hit(trajectory(Newton(lambda _:2*np.diag([1.,10.])),ge,steps=1))==1
    assert np.linalg.norm(trajectory(Adam(.1),g,steps=100)[-1])<.1


def test_probability():
    """Check normalization, density integrals and information identities."""
    q=softmax([1000.,1001.,1002.])
    assert abs(q.sum()-1)<1e-6
    assert np.isclose(bernoulli_pmf([0,1],.3).sum(),1)
    x=np.linspace(-10,10,20001); y=normal_pdf(x,2,.5)
    integral=np.sum((y[:-1]+y[1:])/2*np.diff(x))
    assert np.isclose(integral,1,atol=1e-5)
    p=np.array([.3,.7]);q=np.array([.6,.4])
    assert np.isclose(cross_entropy(p,q),entropy(p)+kl_divergence(p,q))
    assert kl_divergence(p,q)>=0
