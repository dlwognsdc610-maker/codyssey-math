# AI 수학 미션: NumPy로 학습 원리 구현

선형대수, 미적분, 확률통계, 최적화를 하나의 프로젝트에서 수식과 코드로 확인한다.
모델 구현은 NumPy, 그래프는 Matplotlib만 사용했다. 자동미분이나 scikit-learn을 사용하지 않았다.
난수 시드는 42로 고정했다.

## 실행

Debian / Python 3.13.5로 실행 및 테스트했으며 코드 문법은 Python 3.8 이상을 대상으로 한다.
아래 requirements에는 Python 버전에 따른 의존성 버전을 분리했다. 구버전 Python 환경은 별도 실행 검증하지 않았다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 python run_experiments.py
python -m pytest -q
python build_notebooks.py
```

두 노트북은 실행 결과가 저장된 상태로 제공된다. VS Code나 Jupyter에서도 개별 실행할 수 있다.
`build_notebooks.py`는 Jupyter 실행·검증용 도구이며 모든 수학 계산은 NumPy 기반이다.

## 프로젝트 구성

```text
src/
    linear_algebra.py   # 회전·스케일·전단, 면적비, Power Iteration, SVD
    calculus.py         # 중앙차분, gradient와 등고선
    backprop.py         # 2층 신경망 순전파와 수동 역전파
    optimizer.py        # VanillaGD, Momentum, Adam, Newton
    probability.py      # PDF, PMF, Softmax, 정보이론
notebooks/
    backprop_derivation.ipynb
    probability_loss.ipynb
outputs/                # PNG 10개와 results.json
tests/test_math.py      # 7개 테스트 함수
run_experiments.py
build_notebooks.py
requirements.txt
```

## 주요 결과

### 1. 선형대수

2차원 벡터 $p$에 행렬 $A$를 적용하면 $Ap$가 된다. 행렬식의 절댓값 $|\det A|$는 면적 배율이다.
회전(45°), 스케일 $\operatorname{diag}(2,0.5)$, 전단($k=1$)은 모두 행렬식이 1로, 같은 단위 원의 다각형 근사에 대해
변환 전후 면적비 1을 확인했다. 최대 상대 오차는 약 $6.7\times10^{-16}$ 이다.

![Matrix transforms](outputs/01_matrix_transforms.png)

Power Iteration: $v_{t+1}=Av_t/\|Av_t\|$로 정규화하고 $\lambda=v^TAv$ (Rayleigh quotient)로 추정한다.
예제 $A=\begin{bmatrix}4&1\\1&3\end{bmatrix}$에서 36회에 $\lambda=4.6180339887$,
단위 고유벡터 $[0.8506508083,0.5257311123]$를 얻었다. 검증용 `np.linalg.eig`와 상대오차 $1.92\times10^{-16}$.
알고리즘은 절댓값이 유일하게 지배적인 실수 고유값을 가정하고 residual로 수렴을 확인한다.

SVD는 $A=U\Sigma V^T$에서 앞의 $k$개 특잇값만 남겨 $A_k=U_k\Sigma_kV_k^T$로 복원한다.

![SVD comparison](outputs/02_svd_ranks.png)

| k | RMSE | 원본 대비 저장량(원소 수) |
|---:|---:|---:|
| 10 | 0.054776 | 15.69% |
| 50 | 0.025142 | 78.43% |
| 100 | 0.005160 | 156.86% |

참고 가이드의 64×64 이하 이미지로는 $k=100$이 실제 rank가 될 수 없다. 그래서 **128×128** 합성 회색조 이미지를 사용해
세 rank를 실제 비교하고, 64×64 이미지의 $k=100\mapsto64$ 보조 실험도 함께 제공했다.
저장량은 $k(m+n+1)/(mn)$이므로 높은 rank에서 복원은 좋아도 실제 압축이 아닐 수 있다. 이미지 데이터는 NumPy로 생성했으며 외부 저작물이 없다.

[64×64 추가 비교](outputs/03_svd_64_clipped.png)

### 2. 미적분

중앙차분 $f'(x)\approx(f(x+h)-f(x-h))/(2h)$, $h=10^{-5}$. $f(x)=x^2$에서
$f'(3)=6.000000000039306$, 오차 $3.93\times10^{-11}$ (요구사항 $10^{-4}$ 이내).

함수 $x^2+y^2$의 gradient는 $(2x,2y)$이고 등고선의 접선 $(-y,x)$와 내적이 0이다.
수치 검증한 네 점의 내적 절댓값은 최대 약 $2\times10^{-11}$이다.

![Gradient](outputs/04_gradient.png)

### 3. 역전파

[수식 유도 및 실제 계산 노트북](notebooks/backprop_derivation.ipynb)

손계산과 NumPy 결과는 소수점 4자리까지 일치한다. 정답 칸이 비어 있어 예시의 $y=1$을 사용한다.
$z_1=[0.1,0.3]$, $a_1=[0.5250,0.5744]$, $z_2=0.6072$, $\hat y=0.6473$.
$\delta_2=\hat y-y=-0.3527$, $\delta_1=[-0.0440,-0.0517]$.
참고 예시의 두 번째 은닉층 기울기 -0.0513은 정확한 계산값과 다르므로 정정했다.
중앙차분으로 두 가중치 gradient를 독립 비교해 오차 $10^{-8}$ 이내를 확인했다.

### 4. 최적화

$f(x,y)=x^2+y^2$에서 $\nabla f=2(x,y)$, GD는 $w_{t+1}=(1-2\eta)w_t$.
따라서 **$0<\eta<1$이면 수렴**, $\eta=0.5$는 한 번에 원점, $\eta=1$은 진동, $\eta>1$에서 발산한다.
과제의 “lr=0.5 이상 발산”이라는 문구는 이 함수에 수학적으로 맞지 않아 실제 안정성 경계에서 세 경우를 실험했다.
초기점 $(5,5)$, lr=0.1인 GD는 100회 뒤 두 좌표 모두 약 $1.02\times10^{-9}$ (반경 0.1 이내).

![GD learning rate](outputs/06_learning_rate.png)

Momentum은 $v_{t+1}=\beta v_t+g_t$, $w_{t+1}=w_t-\eta v_{t+1}$, $\beta=0.9$를 사용한다.
“원점 반경 0.1 이하에 처음 진입한 시점”으로 비교했다. 진입한 뒤 다시 벗어날 수 있으므로 최종 위치도 별도로 기록했다.

| 함수 및 lr | Vanilla GD | Momentum | Adam | Newton |
|---|---:|---:|---:|---:|
| $x^2+y^2$, 0.1 | 20회 | 10회 | 79회 | 1회 |
| $x^2+10y^2$, 0.01 | 194회 | 37회 | 250회 이내 미진입 | 1회 |

![Elliptic optimizer comparison](outputs/07_optimizer_elliptic.png)

같은 lr에서 Adam이 항상 더 빠르지는 않다. Momentum은 선택한 타원형 함수와 학습률에서 실제로 더 빠르게 도달했고,
Newton은 양의 정부호 이차함수의 정확한 Hessian을 사용해 한 번에 원점으로 이동했다. Newton은 일반 고차원 모델에서는 Hessian 계산·선형계 풀이 비용이 커진다.

[등방성 경로](outputs/05_optimizer_quadratic.png) · [목적함수 수렴곡선](outputs/08_optimizer_loss.png)

### 5. 확률과 손실

[확률분포 및 MLE 유도 노트북](notebooks/probability_loss.ipynb)

- 정규 잡음 $N(0,\sigma^2)$ (고정 분산, 독립 표본): MSE 최소화 = MLE.
- 베르누이 및 카테고리 모형: BCE / categorical cross-entropy 최소화 = MLE.
- softmax는 최대 로짓을 뺀 뒤 계산. $[1000,1001,1002]$에서 확률의 합 $0.9999999999999999$.
- 보너스: Shannon entropy, KL divergence, cross-entropy를 직접 계산하고 $H(p,q)=H(p)+D_{KL}(p\Vert q)$를 검증했다.

![Gaussian PDFs](outputs/09_normal_pdf.png)
![Bernoulli PMFs](outputs/10_bernoulli_pmf.png)

## 검증

Debian에서 `python run_experiments.py`의 요구사항 assert, `python -m pytest -q`의 7개 테스트,
두 Jupyter 노트북의 셀 실행 및 형식 검증을 통과했다.
정확한 측정값은 [outputs/results.json](outputs/results.json)에 있다.

