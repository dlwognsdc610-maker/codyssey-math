"""Generate and execute the two required Jupyter notebooks."""
from pathlib import Path
from textwrap import dedent
import nbformat as nbf
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parent


def md(s):
    """Construct a Markdown cell."""
    return nbf.v4.new_markdown_cell(dedent(s).strip())


def code(s):
    """Construct a Python code cell."""
    return nbf.v4.new_code_cell(dedent(s).strip())


def notebook(cells):
    """Create a notebook using the Python 3 kernel."""
    return nbf.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python','version':'3.13'}})


def write_run(name, cells):
    """Execute and validate a notebook from the project root and save the output."""
    nb=notebook(cells)
    client=NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}})
    client.execute()
    nbf.validate(nb)
    nbf.write(nb,ROOT/'notebooks'/name)


SETUP=code("""
from pathlib import Path
import sys
ROOT = Path.cwd() if (Path.cwd() / 'src').is_dir() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
import numpy as np
np.random.seed(42)
""")
BACKPROP=[
md(r"""
# 2층 신경망 역전파 직접 유도

입력 2개 → 은닉 2개 → 출력 1개, 모든 층은 sigmoid. 손실은 binary cross entropy(BCE).
문제의 정답 칸이 비어 있으므로 제공된 검증 예시와 같이 $y=1$을 사용한다.
모든 벡터를 1차원 NumPy 배열로, $W_1$의 각 행을 은닉 뉴런의 가중치로 해석한다.
"""),
SETUP,
md(r"""
## 1. 순전파

| 기호 | shape | 정의 |
|---|---|---|
| $x$ | (2,) | $[1,0]$ |
| $W_1$ | (2,2) | $[[0.1,0.2],[0.3,0.4]]$ |
| $b_1$ | (2,) | $[0,0]$ |
| $z_1$ | (2,) | $W_1x+b_1$ |
| $a_1$ | (2,) | $\sigma(z_1)$ |
| $W_2$ | (2,) | $[0.5,0.6]$ |
| $b_2$ | scalar | $0$ |
| $z_2$ | scalar | $W_2\cdot a_1+b_2$ |
| $\hat y$ | scalar | $\sigma(z_2)$ |

$\sigma(z)=1/(1+e^{-z})$, $\sigma'(z)=\sigma(z)(1-\sigma(z))$.

### 손계산
$$z_1=\begin{bmatrix}0.1\cdot1+0.2\cdot0\\0.3\cdot1+0.4\cdot0\end{bmatrix}=[0.1,0.3]$$
$$a_1=[(1+e^{-0.1})^{-1},(1+e^{-0.3})^{-1}]=[0.52497919,0.57444252]$$
$$z_2=0.5(0.52497919)+0.6(0.57444252)=0.60715510$$
$$\hat y=(1+e^{-0.60715510})^{-1}=0.64729157$$
$$L=-[y\ln\hat y+(1-y)\ln(1-\hat y)]=-\ln(0.64729157).$$

4자리로 반올림한 출력은 $z_1=[0.1,0.3], a_1=[0.5250,0.5744], z_2=0.6072,\hat y=0.6473$이다.
"""),
md(r"""
## 2. 출력에서 입력 방향으로 역전파

계산 그래프: $L\leftarrow\hat y\leftarrow z_2\leftarrow a_1\leftarrow z_1\leftarrow W_1$.

1. **출력 확률의 미분 (scalar)**
$$\frac{\partial L}{\partial\hat y}=-\frac y{\hat y}+\frac{1-y}{1-\hat y}=-1/0.64729157=-1.54489885.$$

2. **출력 logit의 미분 (scalar)**

연쇄 법칙으로
$$\delta_2=\frac{\partial L}{\partial z_2}=\frac{\partial L}{\partial\hat y}\hat y(1-\hat y)=\hat y-y=-0.35270843.$$
체크포인트: $-0.3527$.

3. **출력 가중치/편향 (2,), scalar**
$$\frac{\partial L}{\partial W_2}=\delta_2a_1=[-0.18516459,-0.20261072],\quad
\frac{\partial L}{\partial b_2}=\delta_2.$$

4. **은닉 활성값 (2,)**
$$\frac{\partial L}{\partial a_1}=\delta_2W_2=[-0.17635422,-0.21162506].$$

5. **은닉 logit (2,)**
$$\delta_1=\frac{\partial L}{\partial z_1}=\frac{\partial L}{\partial a_1}\odot a_1\odot(1-a_1)=[-0.04397852,-0.05173350].$$
체크포인트: $[-0.0440,-0.0517]$.

6. **입력 가중치/편향 (2,2), (2,)**
$$\frac{\partial L}{\partial W_1}=\delta_1x^T=
\begin{bmatrix}-0.04397852&0\\-0.05173350&0\end{bmatrix},\qquad
\frac{\partial L}{\partial b_1}=\delta_1.$$

$x_2=0$이므로 $W_1$의 두 번째 열에 대한 미분은 정확히 0이다. 제공 예제의 $-0.0513$은 참고값이며,
정확한 실수 계산을 유지하면 $-0.0517$이다. 중간값을 4자리로 잘라 다음 단계에 넣지 않고 마지막에만 반올림한다.
"""),
code("""
from src.backprop import forward, backward, bce_from_logit
from src.calculus import gradient
x=np.array([1.,0.]); W1=np.array([[.1,.2],[.3,.4]])
b1=np.zeros(2); W2=np.array([.5,.6]); b2=0.; y_true=1.
z1,a1,z2,y_pred=forward(x,W1,b1,W2,b2)
g=backward(x,W1,b1,W2,b2,y_true)
print('forward:')
for name,value in [('x',x),('W1',W1),('b1',b1),('W2',W2),('b2',b2),
                   ('z1',z1),('a1',a1),('z2',z2),('y_pred',y_pred),
                   ('loss',bce_from_logit(z2,y_true))]:
    print(f'{name:8} shape={np.shape(value)}  value={np.round(value,4)}')
print('backward:')
for name,value in g.items():
    print(f'{name:8} shape={np.shape(value)}  value={np.round(value,4)}')
"""),
md(r"""
## 3. 독립 검증

손계산 결과를 4자리 상수로 넣고, 계산 코드가 반환하는 값을 4자리로 반올림하여 비교한다.
추가로 중앙차분법으로 $W_1,W_2$를 각각 하나씩 섭동하여 BCE를 재평가한다. 자동 미분은 쓰지 않는다.
"""),
code("""
hand_forward=[np.array([.1,.3]),np.array([.5250,.5744]),.6072,.6473]
for value,expected in zip([z1,a1,z2,y_pred],hand_forward):
    np.testing.assert_allclose(np.round(value,4),expected,atol=1e-12)
hand_backward={'d_y':-1.5449,'d_z2':-.3527,'d_W2':[-.1852,-.2026],
               'd_a1':[-.1764,-.2116],'d_z1':[-.0440,-.0517],
               'd_W1':[[-.0440,0],[-.0517,0]],'d_b1':[-.0440,-.0517],'d_b2':-.3527}
for k,v in hand_backward.items():
    np.testing.assert_allclose(np.round(g[k],4),v,atol=1e-12)
loss1=lambda w:bce_from_logit(forward(x,w,b1,W2,b2)[2],y_true)
loss2=lambda w:bce_from_logit(forward(x,W1,b1,w,b2)[2],y_true)
np.testing.assert_allclose(gradient(loss1,W1),g['d_W1'],atol=1e-8)
np.testing.assert_allclose(gradient(loss2,W2),g['d_W2'],atol=1e-8)
print('PASS: forward/backward match to four decimal places; finite differences also match.')
"""),
md("## 결론\nBCE와 sigmoid가 한 쌍이면 출력층 오차가 $\\hat y-y$로 단순화된다. 이 오차를 가중치와 은닉층의 sigmoid 미분에 곱하여 각 매개변수의 gradient를 구한다.")
]
PROB=[
md(r"""
# 확률분포와 손실함수의 연결

정규분포와 베르누이 분포를 비교한 뒤, 독립 표본에 대한 최대우도 추정(MLE)이
왜 MSE와 cross-entropy의 최소화가 되는지 직접 유도한다. 로그는 자연로그를 사용한다.
"""),
SETUP,
code("""
import matplotlib.pyplot as plt
from src.probability import normal_pdf,bernoulli_pmf,softmax,entropy,cross_entropy,kl_divergence
out=ROOT/'outputs'; out.mkdir(exist_ok=True)
"""),
md(r"""
## 1. 정규분포 PDF

$$p(x;\mu,\sigma^2)=\frac1{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right).$$

$N(0,1)$과 $N(2,0.5)$를 비교한다. 두 번째 인자는 분산이다.
분산이 줄면 확률밀도는 평균 주변에 집중되며 곡선 아래 면적은 모두 1이다.
"""),
code("""
xs=np.linspace(-5,6,1000)
fig,ax=plt.subplots(figsize=(7,4.5))
ax.plot(xs,normal_pdf(xs,0,1),label='N(0,1)')
ax.plot(xs,normal_pdf(xs,2,.5),label='N(2,0.5)')
ax.set(xlabel='x',ylabel='Density',title='Gaussian PDFs'); ax.legend()
fig.savefig(out/'09_normal_pdf.png',dpi=160,bbox_inches='tight')
plt.show()
"""),
md(r"""
## 2. 베르누이 PMF

$$\Pr(Y=y)=p^y(1-p)^{1-y},\quad y\in\{0,1\}.$$
$p=0.3$인 경우 $(P(0),P(1))=(0.7,0.3)$, $p=0.7$인 경우 반대다.
"""),
code("""
k=np.array([0,1])
fig,ax=plt.subplots(figsize=(6,4.5))
ax.bar(k-.17,bernoulli_pmf(k,.3),width=.34,label='B(0.3)')
ax.bar(k+.17,bernoulli_pmf(k,.7),width=.34,label='B(0.7)')
ax.set(xticks=k,ylim=(0,1),xlabel='Outcome',ylabel='Probability',title='Bernoulli PMFs')
ax.legend();fig.savefig(out/'10_bernoulli_pmf.png',dpi=160,bbox_inches='tight')
plt.show()
"""),
md(r"""
## 3. Softmax

로짓 $z_j$를 확률로 변환한다.
$$p_j=\frac{e^{z_j}}{\sum_k e^{z_k}}=\frac{e^{z_j-\max z}}{\sum_k e^{z_k-\max z}}.$$
두 식은 동일하나 후자는 overflow를 막는다. 성분의 합은 1이다.
"""),
code("""
pred=softmax([1000.,1001.,1002.])
print('p =',pred,'sum =',pred.sum())
assert abs(pred.sum()-1.0)<1e-6
"""),
md(r"""
## 4. MSE 최소화 = 정규분포 가정 하의 MLE

회귀모델 $y_i=f_\theta(x_i)+\epsilon_i$, $\epsilon_i\sim N(0,\sigma^2)$,
표본은 조건부 독립이고 $\sigma^2>0$은 고정되어 있다고 한다.

$$p(y_i|x_i;\theta)=\frac1{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(y_i-f_\theta(x_i))^2}{2\sigma^2}\right).$$
$$\ell(\theta)=\ln\prod_i p(y_i|x_i;\theta)
=-\frac N2\ln(2\pi\sigma^2)-\frac1{2\sigma^2}\sum_i(y_i-f_\theta(x_i))^2.$$
첫 번째 항은 $\theta$에 무관하고 두 번째 항의 계수는 양의 상수이므로
$$\arg\max_\theta\ell(\theta)=\arg\min_\theta\frac1N\sum_i(y_i-f_\theta(x_i))^2.$$

따라서 MSE는 고정된 분산의 정규 잡음이라는 확률모형의 음의 로그우도와 상수배·상수차 관계다.
이분산이라면 분산으로 가중한 손실이 나타나므로 단순 MSE와 항상 같은 것은 아니다.
"""),
code("""
x=np.array([0.,1.,2.,3.]); y=np.array([.1,1.9,4.2,5.8]); sigma2=.5
candidates=np.linspace(0,4,401)
errors=y[None,:]-candidates[:,None]*x[None,:]
mse=np.mean(errors**2,axis=1)
nll=.5*len(x)*np.log(2*np.pi*sigma2)+np.sum(errors**2,axis=1)/(2*sigma2)
assert np.argmin(mse)==np.argmin(nll)
print('MSE and NLL minimizer:',candidates[np.argmin(mse)])
"""),
md(r"""
## 5. Cross-entropy 최소화 = 베르누이/카테고리 MLE

이진 분류에서는 $p_i=P(Y_i=1|x_i;\theta)$이며
$$p(y_i|x_i;\theta)=p_i^{y_i}(1-p_i)^{1-y_i}.$$
$$-\ell(\theta)=-\sum_i[y_i\ln p_i+(1-y_i)\ln(1-p_i)].$$
$N$으로 나누면 평균 BCE이다. 정확히 음의 로그우도이므로 MLE와 동치다.

$C$개 범주의 경우 one-hot 벡터 $y_{ic}$와 softmax 확률 $p_{ic}$에 대해
$$p(y_i|x_i;\theta)=\prod_{c=1}^C p_{ic}^{y_{ic}},\qquad
-\frac1N\ln\prod_i p(y_i|x_i;\theta)=-\frac1N\sum_i\sum_c y_{ic}\ln p_{ic}.$$

이는 categorical cross-entropy다. 실제 분포 $p$와 예측 분포 $q$ 사이에는
$$H(p,q)=-\sum_c p_c\ln q_c=H(p)+D_{KL}(p\Vert q)$$
가 성립하므로 데이터의 엔트로피가 고정될 때 cross-entropy 최소화는 KL 최소화와도 같다.
"""),
code("""
ys=np.array([1,0,1,1,0])
grid=np.linspace(.001,.999,999)
loglik=np.sum(ys[None,:]*np.log(grid[:,None])+(1-ys[None,:])*np.log(1-grid[:,None]),axis=1)
bce=-loglik/len(ys)
assert np.argmin(bce)==np.argmax(loglik)
print('Bernoulli MLE:',grid[np.argmax(loglik)],'sample frequency:',ys.mean())
p=np.array([.2,.3,.5]);q=np.array([.4,.4,.2])
print('H(p)=',entropy(p),'H(p,q)=',cross_entropy(p,q),'KL=',kl_divergence(p,q))
assert abs(cross_entropy(p,q)-entropy(p)-kl_divergence(p,q))<1e-12
logits=np.array([[2.,1.,0.],[.1,2.,.5]])
labels=np.array([[1.,0,0],[0,1.,0.]])
probs=softmax(logits,axis=1)
categorical_ce=-np.sum(labels*np.log(probs))/len(labels)
likelihood=np.prod(np.sum(labels*probs,axis=1))
np.testing.assert_allclose(categorical_ce,-np.log(likelihood)/len(labels))
print('Categorical CE = mean negative log-likelihood:',categorical_ce)
"""),
md("## 결론\n회귀에서는 일정한 정규 잡음의 MLE가 MSE가 되고, 분류에서는 베르누이 또는 카테고리 우도의 MLE가 cross-entropy가 된다. 두 손실은 가정하는 확률모형이 다르다.")
]

if __name__=='__main__':
    write_run('backprop_derivation.ipynb',BACKPROP)
    write_run('probability_loss.ipynb',PROB)
    print('Both notebooks executed and validated.')
