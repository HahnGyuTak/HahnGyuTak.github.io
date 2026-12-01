---
title: "[Paper Review] DiffusionGemma"
description: "Gemma 4를 discrete text diffusion으로 바꾸는 구조, self-conditioning과 entropy-bounded sampler, SFT·sampler distillation·RL이 생성 속도와 성능에 미치는 영향을 정리한다."
date: 2026-12-01 13:30:00 +0900
categories: [Paper Review, NLP]
tags: [NLP, LLM, Diffusion, Transformer, MoE, Reinforcement Learning, Google]
use_math: true
typora-root-url: ../../../
---

# **[논문 리뷰] DiffusionGemma Technical Report**

> **DiffusionGemma Technical Report**
>
> DiffusionGemma Team, Google DeepMind
>
> arXiv preprint, 2026
>
> [[arXiv](https://arxiv.org/abs/2608.00146v1)] [[Github](https://github.com/google-deepmind/gemma/tree/main/gemma/diffusion/hackable_diffusion_adapter)] [[Hugging Face](https://huggingface.co/google/diffusiongemma-26B-A4B-it)] [[Project Page](https://deepmind.google/models/gemma/diffusiongemma/)]

## **Background**

### **Autoregressive 생성에서 느린 것은 무엇인가**

일반적인 autoregressive language model은 이미 생성한 token을 조건으로 다음 token을 예측한다. Prompt $h$에서 길이 $L$의 응답 $y$를 생성한다면 다음처럼 분해한다.

$$
p_\theta(y\mid h)=\prod_{i=1}^{L}p_\theta(y^i\mid h,y^{<i})
$$

- $h$: system instruction, 사용자 질문 등 입력 context
- $y^i$: 응답의 $i$번째 token
- $y^{<i}$: 해당 위치보다 앞에서 생성한 token sequence
- $\theta$: language model의 parameter

이때 응답 길이가 1,024 token이면 보통 1,024번의 순차적인 decoding forward가 필요하다. KV cache는 이전 token의 key와 value를 재계산하는 비용을 줄여주지만, 다음 token을 결정하기 위해 현재 forward가 끝나야 하는 의존성은 남는다.

단일 요청이나 작은 batch에서는 GPU가 할 수 있는 연산에 비해 한 번에 처리하는 token 수가 작다. Expert weight나 KV cache를 메모리에서 읽어오는 동안 연산 장치가 충분히 활용되지 못할 수 있다. 따라서 **생성 token당 FLOPs를 줄이는 것**과 **사용자가 답변을 받는 시간을 줄이는 것**이 항상 같은 방향으로 움직이지는 않는다.

한 번에 더 많은 token을 처리해 메모리에서 가져온 weight를 재사용할 수 있다면, FLOPs가 늘어도 wall-clock time은 줄어들 수 있다. DiffusionGemma가 활용하는 지점이다.

### **Text Diffusion과 Canvas**

[DDPM 리뷰](/posts/DDPM/)에서는 연속적인 이미지에 noise를 더하고 이를 제거했다. 텍스트에서는 token이 vocabulary의 정수 index이므로, 이 논문은 **token을 무작위 vocabulary token으로 교체하는 discrete diffusion**을 사용한다.

반복적으로 수정하는 고정 길이 token sequence를 **canvas**라고 부른다. DiffusionGemma의 기본 canvas 길이는 256이다.

처음에는 각 위치에 무작위 token이 들어 있다. 모델은 전체 canvas를 읽고 각 위치의 깨끗한 token 분포를 예측한다. 이를 이용해 canvas를 바꾸고, 새 canvas를 다시 읽는다. 여러 위치의 예측이 같은 forward에서 이루어지므로 앞 위치부터 하나씩 완성할 필요가 줄어든다.

예를 들어 문장 앞부분의 답과 뒷부분의 풀이를 같은 canvas에 둔다면, 뒤쪽 풀이가 구체화되는 동안 앞쪽 답도 함께 수정할 수 있다. 다만 전체 응답은 여러 canvas를 순서대로 생성하므로, **병렬 수정이 가능한 범위는 현재 canvas 안**이다.

### **한 번의 병렬 예측과 문장 전체의 의존성**

256개 위치를 동시에 예측하더라도, 그 위치들이 서로 무관하다는 뜻은 아니다. 각 위치의 transformer hidden state는 bidirectional attention으로 현재 canvas 전체를 읽는다.

남는 문제는 **같은 step에서 새로 뽑은 다른 위치의 token을 아직 볼 수 없다**는 점이다. 예를 들어 두 위치에서 단수 주어와 복수 동사를 동시에 선택할 수 있다. 다음 denoising step은 그 선택이 반영된 canvas를 다시 읽으며 조합을 조정한다.

이 논문의 self-conditioning과 entropy-bounded sampler는 이러한 반복 과정에서 예측 정보를 넘기고, 한 번에 확정적으로 사용할 token의 범위를 조절한다.

## **Introduction**

DiffusionGemma는 공개된 **Gemma 4 26B A4B**의 가중치에서 시작해 text diffusion을 학습한 모델이다. Table 1의 정확한 parameter 수는 전체 **25.2B**, token당 activated parameter는 **3.85B**다. Activated 수에는 vision encoder를 포함하지 않는다.

MoE에는 128개 routed expert 중 token당 8개를 선택하는 경로와 shared expert가 있다. 이 backbone에 self-conditioning용 약 7.8M parameter의 MLP를 추가한다. 기존 모델의 언어·추론·멀티모달 능력을 재사용하면서, 같은 transformer가 noisy token block을 복원하도록 학습하는 접근이다.

![Figure 2. Gemma 4 가중치에서 출발해 SFT와 sampler distillation·reinforcement learning을 수행하는 학습 과정](/assets/img/2026-12-01-DiffusionGemma/fig-02-training-recipe.png)

Figure 2의 첫 단계는 **SFT로 denoising을 학습**하는 것이고, 두 번째 단계는 **sampler distillation과 RL로 적은 step에서도 좋은 결과를 만들도록 조정**하는 것이다. 두 단계를 합친 추가 학습 token budget은 출발 AR 모델의 전체 학습 token budget의 10% 미만이다. 이미 수행된 AR 학습 비용과 이번 변환 비용은 함께 구분해서 읽어야 한다.

### **Goal**

기존 AR 모델의 능력을 재사용하면서, **작은 batch에서 한 번의 forward당 유효하게 생성하는 token 수를 늘려 응답 지연을 줄이는 것**이다.

### **Motivation**

- AR decoding은 token 사이의 순차 의존성 때문에 작은 batch에서 GPU 연산 자원을 충분히 쓰기 어렵다.
- Diffusion의 병렬 예측도 denoising step이 많으면 실제 속도 이득이 작아진다.
- 이미 학습한 AR 가중치를 재사용하면 처음부터 diffusion model을 pretrain하는 비용을 줄일 수 있다.
- 빠른 sampling에서 발생하는 반복·추론 붕괴를 학습 단계에서 줄여야 한다.

### **Contributions**

1. Causal context encoder와 bidirectional canvas decoder가 가중치를 공유하는 block-AR 생성 구조를 사용한다.
2. Multinomial diffusion, self-conditioning, entropy-bounded sampling과 adaptive stopping을 결합한다.
3. SFT 이후 sampler distillation과 RL을 함께 적용해 성능과 forward당 생성량을 개선한다.
4. 단일 사용자 속도, 여러 사용자 throughput, AR mode의 능력 보존과 downstream fine-tuning을 평가한다.

![Figure 1. GPQA-Diamond와 LiveCodeBench-v6의 평균 성능과 output decoding speed 비교](/assets/img/2026-12-01-DiffusionGemma/fig-01-pareto.png)

Figure 1은 오른쪽으로 갈수록 빠르고 위로 갈수록 평가 점수가 높다. 핵심은 DiffusionGemma가 기존 Gemma 4와 **다른 성능·속도 절충점**을 만든다는 것이다. 각 점의 GPU, precision, API 측정 조건은 서로 다르며, 자세한 비교 조건은 Experiments에서 구분한다.

## **Related Work**

### **Masked Prediction에서 Discrete Generation으로**

[BERT](/posts/BERT/)는 주변 token을 양방향으로 읽으며 가려진 token을 복원한다. 이러한 복원 학습은 discrete diffusion의 배경이 되지만, 생성 모델에는 초기 noise에서 완성된 sequence까지 이동하는 sampling 과정이 추가로 필요하다.

Discrete diffusion에서도 corruption 방식을 다르게 정할 수 있다. Masked diffusion은 mask 상태를 활용하고, DiffusionGemma의 multinomial diffusion은 vocabulary 전체에서 무작위 token을 넣는다. 현재 canvas의 모든 위치가 다른 token으로 바뀔 수 있어, 앞 step에서 선택했던 token도 다시 수정할 수 있다.

### **Continuous Text Diffusion과 Speculative Decoding**

Token을 embedding 공간에 놓고 연속 diffusion을 수행하는 계열도 있다. 이 경우 representation과 token으로 되돌리는 방식이 중요하다. DiffusionGemma는 discrete token 상태를 직접 바꾸고, self-conditioning 경로에는 연속적인 예측 정보를 전달한다.

Speculative decoding은 작은 drafter가 제안한 token들을 target AR 모델이 검증하는 방식이다. 여러 token을 한꺼번에 처리하지만 draft 생성 비용과 acceptance rate가 속도를 제한한다. DiffusionGemma의 TD mode에서는 denoising을 거쳐 만든 canvas가 그대로 결과가 되며, 별도 AR target의 검증 단계는 두지 않는다.

## **Method**

### **Multinomial Corruption과 Clean Token Prediction**

Canvas를 $x_t\in\mathcal{V}^{C}$라고 하자. $t=0$은 깨끗한 데이터, $t=1$은 완전히 무작위화된 상태다. 각 위치의 corruption을 독립적으로 적용하면 원문 Eq. (1)의 forward probability path는 다음과 같다.

$$
q_t(x_t\mid x_0)
=\prod_{i=1}^{C}
\left[
\kappa_t\delta(x_t^i,x_0^i)
+(1-\kappa_t)\frac{1}{V}
\right]
$$

- $\mathcal{V}$: token vocabulary, $V=\lvert\mathcal{V}\rvert$. 모델의 vocabulary 크기는 약 262k다.
- $C$: canvas 길이. 기본값은 256이다.
- $x_0^i,x_t^i$: 위치 $i$의 clean token과 시간 $t$의 noisy token
- $\kappa_t$: clean token을 유지하는 비율. $\kappa_0=1$, $\kappa_1=0$이다.
- $\delta(a,b)$: 두 값이 같으면 1, 다르면 0인 Kronecker delta

SFT에서는 $t$를 $[0,1]$에서 균등하게 뽑고 각 위치를 확률 $t$로 무작위 교체한다. 따라서 이때의 schedule은 $\kappa_t=1-t$로 읽을 수 있다. 무작위로 뽑은 token이 우연히 원래 token과 같을 수도 있다.

모델은 noisy canvas에서 각 위치의 **원래 clean token 분포**를 예측한다. 이 예측 분포와 sampler를 함께 사용해 다음 canvas를 만든다. 이미지 diffusion에서 noise vector를 예측하는 설명을 token index에 그대로 적용하면 이 학습 target을 놓치기 쉽다.

![Figure 3. 두 token으로 단순화한 discrete diffusion의 확률 경로와 개별 sample의 이동](/assets/img/2026-12-01-DiffusionGemma/fig-03-discrete-diffusion.png)

Figure 3의 가로·세로 축은 설명을 위해 나눈 형용사와 명사 후보다. 배경은 sequence에 대한 확률 분포, 검은 원은 한 sample이 실제로 지나간 discrete 상태다. 시간에 따라 분포는 점차 데이터 쪽으로 이동하지만, 개별 token은 후보 사이를 뛰어다닌다.

### **Causal Encoder와 Bidirectional Decoder**

![Figure 4. Context encoding, canvas denoising, encode-and-append로 이어지는 생성 pipeline](/assets/img/2026-12-01-DiffusionGemma/fig-04-generation-pipeline.png)

Figure 4는 긴 응답을 생성하는 전체 흐름이다.

1. Prompt를 causal attention으로 처리해 context KV cache를 만든다.
2. 무작위 256-token canvas를 만들고, context cache와 현재 canvas를 읽으며 denoise한다.
3. 완성된 canvas를 causal encoder에 다시 통과시켜 새 key와 value를 cache에 추가한다.
4. 이 cache를 조건으로 다음 canvas를 생성한다.

첫 단계의 context encoding은 다음처럼 쓴다.

$$
H=\operatorname{Encoder}_\theta(h)
$$

- $h$: prompt와 이미 주어진 context. 멀티모달 입력에서는 image feature도 포함할 수 있다.
- $H$: context token의 layer별 key와 value를 저장한 KV cache
- $\operatorname{Encoder}_\theta$: 가중치 $\theta$를 causal attention mask로 사용하는 transformer forward

Encoder와 decoder는 **같은 backbone 가중치 $\theta$**를 공유한다. Encoder는 sequence history에 causal mask를 쓰고, decoder는 현재 canvas 내부에 bidirectional attention을 쓰며 context cache를 참조한다.

완성된 canvas를 $\hat{x}_0$라 하면 cache 갱신은 아래처럼 나타낸다.

$$
H\leftarrow H\oplus\operatorname{Encoder}_\theta(\hat{x}_0)
$$

- $\hat{x}_0$: 현재 block에서 완성한 clean canvas
- $\oplus$: 새 canvas의 key와 value를 기존 cache 뒤에 이어 붙이는 연산

이 encoder pass도 기존 context에 이어서 수행한다. 이전 context 전체를 다시 계산하는 것은 아니지만, **다음 canvas를 시작하기 위한 추가 forward**가 들어간다.

Causal encoder에서는 예전 context의 representation이 새 canvas 때문에 바뀌지 않으므로 cache를 계속 확장할 수 있다. 그 대가로 이전 canvas는 이후 canvas를 보고 고쳐 쓰지 않는다. 예를 들어 첫 canvas에 잘못 쓴 답을 세 번째 canvas의 풀이로 수정하는 동작까지 지원하는 구조는 아니다.

### **Self-Conditioning으로 이전 예측을 전달하기**

Decoder가 받는 것은 현재 noisy token, context cache, 이전 step의 예측 정보다.

$$
L_t=\operatorname{Decoder}_\theta(x_t,z_t,H)
\in\mathbb{R}^{C\times V}
$$

- $L_t$: 각 canvas 위치와 vocabulary token에 대한 logit
- $z_t\in\mathbb{R}^{C\times d}$: 이전 denoising step의 예측에서 얻은 self-conditioning signal
- $d$: token embedding dimension

이후 clean token 확률과 다음 self-conditioning signal을 계산한다.

$$
\begin{aligned}
\hat{p}_{0,t}&=\operatorname{Softmax}(L_t/\tau_t),\\
z_{t-\Delta t}&=\operatorname{FFW}(\hat{p}_{0,t}E),\\
x_{t-\Delta t}&\sim\operatorname{Step}(x_t,\hat{p}_{0,t}).
\end{aligned}
$$

- $\hat{p}_{0,t}\in[0,1]^{C\times V}$: 현재 step에서 예측한 clean token의 categorical distribution
- $\tau_t$: sampling temperature
- $E\in\mathbb{R}^{V\times d}$: token embedding matrix
- $\operatorname{FFW}$: self-conditioning용 feedforward network
- $\Delta t=1/N$: 최대 denoising budget $N$으로 정한 시간 간격
- $\operatorname{Step}$: 예측 확률로 다음 discrete canvas를 만드는 transition rule

$\hat{p}_{0,t}E$의 각 행은 vocabulary embedding을 확률로 가중합한 벡터다. 가장 유력한 token 하나만 넘기는 것보다 여러 후보에 대한 정보를 전달할 수 있다. 초기 self-conditioning signal $z_1$은 0이다.

Discrete 경로의 $x_t$와 연속 경로의 $z_t$는 함께 다음 decoder로 들어간다. Sampler가 일부 위치를 무작위로 바꾸더라도, 이전 확률 예측은 $z_t$를 통해 다음 step에 전달될 수 있다.

### **Entropy-Bounded Sampling**

기본 sampler는 모든 위치를 같은 방식으로 확정하지 않는다. 현재 예측이 확실한 위치부터 선택하고, 남은 위치는 다시 무작위화한다.

먼저 temperature를 시간에 따라 낮춘다.

$$
\tau_t=(0.8-0.4)t+0.4
$$

- $\tau_t$: 현재 noise time $t$의 temperature
- $0.8,0.4$: 시작과 마지막 noise time에 대응하는 schedule endpoint

초기에는 상대적으로 다양한 후보를 탐색하고, 이후에는 확률을 더 뾰족하게 만든다. 각 위치의 불확실성은 entropy로 계산한다.

$$
e_t^i=-\sum_{v\in\mathcal{V}}\hat{p}_{0,t}^i(v)
\log\hat{p}_{0,t}^i(v)
$$

- $e_t^i$: 위치 $i$의 predictive entropy
- $\hat{p}_{0,t}^i(v)$: 해당 위치의 clean token이 $v$일 확률

한 step의 처리 순서는 다음과 같다.

1. 전체 canvas의 clean token 분포를 예측하고 token 후보를 sampling한다.
2. 위치들을 entropy가 작은 순서로 정렬한다.
3. Entropy budget $b=0.1$에 따라 선택한 위치에는 sampled token을 넣는다.
4. 선택하지 않은 위치에는 vocabulary에서 새로 뽑은 무작위 token을 넣는다.
5. 갱신된 canvas와 self-conditioning signal로 다음 denoising을 수행한다.

여기서 선택된 token도 **다음 step에서 다시 바뀔 수 있다**. 현재 canvas의 위치들을 영구적으로 잠그는 방식은 아니다. 이전 canvas로 넘어갔을 때 그 block이 고정된다.

<details><summary>Algorithm 1의 entropy budget은 어떻게 token 수를 정하는가?</summary>
  <div markdown="1">

Entropy 오름차순으로 정렬한 위치 index를 $\pi_1,\ldots,\pi_C$라 하면, 원문 Algorithm 1은 다음처럼 선택 크기를 정한다.

$$
k=\max\left\{
m\in\{1,\ldots,C\}:
\sum_{j=1}^{m-1}e_t^{\pi_j}\leq b
\right\},
\qquad U=\{\pi_1,\ldots,\pi_k\}
$$

- $\pi_j$: entropy가 $j$번째로 작은 token 위치
- $k$: 이번 step에서 sampled token을 사용할 위치 수
- $U$: 선택된 위치 집합
- $b=0.1$: entropy budget

합의 마지막 index가 $m-1$이라는 점에 주의해야 한다. $m=1$이면 빈 합이 0이므로 적어도 한 위치는 선택할 수 있다. 마지막으로 포함되는 위치의 entropy까지 더한 합이 항상 $b$ 이하라는 규칙과는 다르다.

Sampled canvas를 $x_D$라 하면 실제 다음 입력은 다음과 같다.

$$
x_{t-\Delta t}^{i}=
\begin{cases}
x_D^i,&i\in U,\\
\tilde{x}^{i},\quad \tilde{x}^{i}\sim\operatorname{Unif}(\mathcal{V}),&i\notin U.
\end{cases}
$$

- $x_D^i$: $\hat{p}_{0,t}^i$에서 뽑은 token
- $\tilde{x}^i$: 새로 뽑은 uniform noise token

Token별 entropy를 이용해 같은 step에서 병렬로 사용할 예측 범위를 제어한다. 같은 step의 다른 위치에서 새로 뽑은 token을 아직 볼 수 없으므로, 불확실한 위치를 한꺼번에 선택할 때 생기는 조합의 불일치를 줄이려는 설계다. 이 선택 규칙 자체가 문장의 사실 정확성이나 최종 답의 정답 여부를 검사하지는 않는다.

  </div>
</details>

<br>

### **Adaptive Stopping**

최대 48번을 항상 수행하면, 쉬운 canvas에도 같은 비용을 쓴다. 기본 sampler는 아래 두 조건을 **동시에** 만족하면 일찍 종료한다.

$$
\bar{e}_t=\frac{1}{C}\sum_{i=1}^{C}e_t^i\leq0.005,
\qquad
\hat{x}_{0\mid t}=\hat{x}_{0}^{\mathrm{prev}}
$$

- $\bar{e}_t$: 전체 canvas의 평균 predictive entropy
- $\hat{x}_{0\mid t}=\arg\max_v L_t$: 현재 step의 위치별 argmax로 만든 deterministic sequence
- $\hat{x}_{0}^{\mathrm{prev}}$: 직전 step의 deterministic sequence

첫 step 이후부터 검사하며, **전체 argmax sequence가 두 step 연속 같아야 한다**. 조건을 만족하면 현재 argmax를 반환한다. 최대 budget에 도달한 경우에도 마지막 argmax를 반환한다.

기본 budget $N=48$은 48번을 보장하는 설정이 아니다. 실제 사용 step 수는 출력 내용에 따라 달라진다. 또한 일찍 종료하면 temperature schedule의 마지막 endpoint에 도달하기 전에 끝날 수 있다.

![Figure 5. Task별 effective denoising steps의 median과 사분위수](/assets/img/2026-12-01-DiffusionGemma/fig-05-adaptive-stopping.png)

Figure 5는 task마다 수렴에 필요한 step이 다름을 보여준다. HumanEval처럼 비교적 짧고 구조가 있는 코드와 LiveCodeBench 같은 어려운 코드 문제도 같은 분포를 갖지 않는다. 단순히 코드·자연어라는 큰 구분만으로 계산량이 정해지지 않는다.

반면 entropy는 **모델 자신의 확신**이다. 같은 잘못된 token을 반복하는 상태도 낮은 entropy와 안정된 argmax를 만들 수 있다. 이 현상이 SFT checkpoint에서 실제로 나타나므로, stopping rule만으로 빠르고 좋은 생성을 얻을 수는 없다.

### **Stage 1. SFT로 Denoising 학습하기**

SFT에서는 prompt와 앞쪽 clean canvas를 context로 제공하고, 현재 canvas에 noise를 넣어 원래 token을 복원하도록 학습한다.

$$
\mathcal{L}_{\mathrm{SFT}}(\theta)
=-\sum_{i=1}^{C}
\log p_\theta(x_0^i\mid x_t,z_t,H)
$$

- $x_0^i$: 학습 데이터의 정답 token
- $x_t$: sampled noise level로 오염시킨 canvas
- $H$: prompt와 앞쪽 clean token의 KV cache
- $p_\theta$: decoder logit에 softmax를 적용한 clean token 분포

Loss는 noise로 교체했는지와 관계없이 canvas의 모든 위치에 적용한다.

Attention mask는 현재 denoising block 안에서 양방향 읽기를 허용한다. 여러 noisy block을 함께 처리할 때는 다른 denoising block을 조건으로 읽지 못하도록 block-diagonal mask를 사용한다. 앞쪽의 clean history를 읽는 경로와 현재 noisy block 안의 attention을 구분하는 것이다.

![Figure 6. SFT가 진행되면서 변하는 thinking·non-thinking benchmark 성능](/assets/img/2026-12-01-DiffusionGemma/fig-06-sft-progress.png)

Figure 6에서는 non-thinking 성능이 비교적 적은 SFT로 올라오지만, 일관된 reasoning trace를 생성하는 thinking 성능은 더 긴 학습을 요구한다. 이 그림은 adaptive stopping을 사용하면서 최대 $N=192$로 평가한다. 최종 모델의 기본 budget 48과 조건이 다르다.

AR 가중치를 초기값으로 썼다는 것만으로 bidirectional denoising 능력이 바로 생기지는 않는다. 특히 적은 step으로 sampling하면, 중간까지 올바른 풀이를 생성하다가 같은 숫자나 괄호를 반복하는 식으로 붕괴할 수 있다.

### **Stage 2. Sampler Distillation과 RL**

SFT 이후에는 **성능을 높이는 것**과 **denoising step을 줄이는 것**을 함께 학습한다. 논문은 이를 **SD·RL**이라고 부른다.

SFT 가중치에서 출발한 모델이 online teacher로서 trajectory를 만든다. Teacher는 높은 최대 denoising budget과 완만한 temperature annealing으로 좋은 reference를 생성한다. 이 trajectory를 활용하는 공동 학습이 reward를 높이고, 좋은 출력을 적은 step으로 생성하도록 sampler를 distill한다.

Teacher가 학습 도중 생성하는 trajectory도 달라진다. 예측 entropy가 낮아지면 adaptive stopping이 더 일찍 작동하므로, teacher의 trajectory가 짧아진다. 이 과정에서 학습 대상이 자연스럽게 짧은 trajectory 쪽으로 이동하는 curriculum 효과가 나타난다.

![Figure 8. SD·RL 진행 중 평균 reward와 teacher의 effective denoising steps 변화](/assets/img/2026-12-01-DiffusionGemma/fig-08-sdrl-training.png)

Figure 8에서 reward는 올라가고 필요한 step은 내려간다. Reward 상승이 둔화된 뒤에도 step 감소가 이어질 수 있다. 같은 답변 품질에 필요한 forward가 줄어드는 것이므로, 두 축을 함께 봐야 한다.

논문은 공동 학습의 역할과 dynamics를 설명하지만, **SD·RL objective의 구체적인 수식, reward 항별 계수, teacher 갱신 방식은 제시하지 않는다**. 따라서 이 설명에서 특정 PPO·KL loss나 고정된 별도 teacher 구조를 가정해 채워 넣지는 않는다.

### **TPF와 Effective Denoising Steps**

256개 위치를 병렬 처리한다고 해서 한 번의 forward가 최종 256 token을 생성하는 것은 아니다. 같은 canvas를 여러 번 읽고, block 사이에는 cache를 갱신하는 pass도 필요하다.

전체 응답에 대해 다음처럼 정의한다.

$$
\begin{aligned}
T&=\sum_{k=1}^{K}C_k,\\
D&=\sum_{k=1}^{K}N_k,\\
\mathrm{EDS}&=\frac{\sum_{k=1}^{K}N_kC_k}{T},\\
\mathrm{TPF}&=\frac{T}{D+K-1}.
\end{aligned}
$$

- $K$: 생성한 canvas 수
- $C_k\leq C$: $k$번째 canvas의 유효 출력 token 수. 마지막 canvas는 turn 종료 전까지만 센다.
- $N_k\leq N$: 해당 canvas에서 실제 수행한 denoising step 수
- $T,D$: 전체 유효 token 수와 denoising forward 수
- $\mathrm{EDS}$: 유효 token 수로 가중한 effective denoising steps
- $\mathrm{TPF}$: 전체 생성 forward 한 번당 유효 출력 token 수
- $K-1$: canvas 사이에서 clean token을 encode해 cache를 갱신하는 추가 pass 수

EDS는 마지막의 짧은 canvas가 단순한 canvas 평균을 지나치게 낮추지 않도록 token 수로 가중한다. TPF는 전체 생성 비용에 해당하는 분모를 사용한다.

<details><summary>평균 12 step이면 왜 256 나누기 12가 정확한 TPF가 아닌가?</summary>
  <div markdown="1">

모든 canvas가 256 token으로 가득 차고 각각 $n$번 denoise하는 단순한 경우를 생각하면 다음과 같다.

$$
\mathrm{TPF}
=\frac{256K}{nK+K-1}
\longrightarrow\frac{256}{n+1}
\quad(K\text{가 커질 때})
$$

- $n$: 이 단순화에서 canvas당 동일하게 수행한 denoising step 수

$n=12$이면 긴 응답의 근삿값은 약 19.7 TPF다. Canvas 사이의 추가 encoding 비용 때문에 256/12보다 작다.

실제 데이터에서는 $N_k$가 서로 다르고 마지막 canvas가 덜 채워질 수 있다. EDS와 TPF도 각각 다른 집계식을 쓰므로, 발표된 평균 EDS 하나에서 평균 TPF를 정확하게 역산할 수 없다.

  </div>
</details>

<br>

### **적은 Forward가 실제 속도로 이어지는 조건**

Diffusion forward는 256 token을 처리하므로 AR의 single-token forward보다 무겁다. 속도 이득을 이해하기 위한 근사식은 다음과 같다.

$$
\text{Speedup}\approx\frac{\mathrm{TPF}}{r},
\qquad
r=\frac{t_{\mathrm{diffusion}}}{t_{\mathrm{AR}}}
$$

- $t_{\mathrm{diffusion}},t_{\mathrm{AR}}$: 각 방식의 forward에 걸리는 시간
- $r$: diffusion forward의 상대적인 비용

TPF를 높이는 학습과 forward당 비용을 낮추는 구현이 함께 필요하다. 전체 token 수가 줄어드는 효과도 답변 완료 시간에 추가로 작용한다.

![Figure 11. 단일 요청의 AR와 diffusion forward에 대한 GPU kernel time 분해](/assets/img/2026-12-01-DiffusionGemma/fig-11-gpu-breakdown.png)

Figure 11은 H100·FP8·batch size 1에서 입력 4,096 token, 출력 1,024 token으로 측정한 **GPU kernel time**이다. Diffusion은 256 token을 처리하면서 single-token AR step보다 약 3.2배 오래 걸린다.

주요 추가 비용은 다음과 같다.

- **MoE**. PG-19에서 token 하나는 8개 routed expert를 선택하지만, 256-token canvas 전체로는 layer당 평균 약 84개의 서로 다른 expert가 활성화된다. 이 조건에서 MoE kernel은 약 4.3배 느리다.
- **Sampling**. 큰 vocabulary에 대한 canvas 전체 softmax와 self-conditioning embedding 계산 등이 필요하다. Sampling 비용은 AR의 0.56ms에서 diffusion의 3.06ms로 증가한다.
- **Attention**. Canvas 내부의 bidirectional attention이 필요하다. FlashAttention-4를 사용한 조건에서도 attention kernel은 약 4배 느리다.

GPU kernel 합계와 CPU 처리까지 포함한 시간도 구별해야 한다. 논문이 보고한 diffusion step은 GPU kernel 기준 12.63ms, end-to-end 기준 평균 13.56ms다. 이 차이는 detokenization 등의 overhead에서 발생한다.

Adaptive stopping과 encode·denoise 전환을 CPU에서 매번 판정하면 GPU synchronization 비용도 커진다. 논문은 asynchronous scheduling과 sequence별 causal attention flag를 사용해 이 전환을 GPU 쪽에서 처리한다.

## **Experiments**

### **비교 모델과 측정 조건**

DiffusionGemma는 **TD·AR generation**, 각각의 **thinking·non-thinking**을 나누어 평가한다. 기본 비교는 thinking을 켠 TD mode다. AR mode에서는 같은 최종 가중치를 causal attention 구조로 다시 로드한다.

비교 대상은 출발 모델인 Gemma 4 26B A4B, open-weight diffusion 모델 LLaDA 2.1 Flash 100B와 Nemotron Diffusion 14B, closed model Mercury 2다.

| 모델 | 속도 측정 환경 |
| --- | --- |
| DiffusionGemma·Gemma 4 | H100 1장, FP8, batch size 1 |
| Nemotron Diffusion 14B | H100 1장, bfloat16, batch size 1 |
| LLaDA 2.1 Flash 100B | B200 8장, bfloat16, batch size 1 |
| Mercury 2 | OpenRouter API 응답에서 generation speed 추정 |

수학·지식·코드·instruction following·agent task·멀티모달 이해를 평가한다. Codeforces ELO는 rating이므로 다른 benchmark의 0–100 점수와 같은 단위로 평균내지 않는다.

TPS, TPF와 출력 길이의 대표 평균은 **AIME 2026, GPQA-Diamond, LiveCodeBench-v6, MGSM, HumanEval, LBPP, Natural2Code의 7개 benchmark**를 사용한다. Figure 1의 Pareto plot은 이 중 GPQA-Diamond와 LiveCodeBench-v6 두 개의 평균이다.

### **능력은 얼마나 유지되고, 어디서 손실되는가**

![Table 3. DiffusionGemma의 TD·AR mode와 Gemma 4 및 다른 diffusion 모델의 성능·속도 비교](/assets/img/2026-12-01-DiffusionGemma/table-03-main-comparison.png)

Table 3에서 출발 Gemma 4와 DiffusionGemma TD를 비교하면 성능 손실이 task마다 다르다.

- **AIME 2026**. Gemma 4의 88.3에서 TD 69.1로 **19.2point 하락**한다.
- **GPQA-Diamond**. 82.3에서 73.2로 **9.1point 하락**한다.
- **LiveCodeBench-v6**. 77.1에서 69.1로 **8.0point 하락**한다.
- **IFEval**. 98.7에서 97.4로 **1.3point 하락**한다.
- **Tau2 Telecom**. 43.0에서 28.1로 **14.9point 하락**한다.

이 비교에서 Gemma 4는 MTP를 사용하는 AR serving이다. 높은 text throughput과 모든 능력의 동일한 보존을 하나의 주장으로 묶어서는 안 된다.

같은 DiffusionGemma 가중치를 AR mode로 사용하면 AIME 84.2, GPQA 79.8, LiveCodeBench 71.4로 TD보다 높아진다. 출발 모델 대비 손실과 별개로, **diffusion 학습을 거친 가중치에도 AR 생성 능력이 상당 부분 남아 있다**는 결과다.

Thinking도 모든 task에서 이득을 보장하지 않는다. MMMU-Pro는 TD thinking **54.3**, non-thinking **66.0**이다. 논문은 멀티모달 prompt에서 thought channel의 closing tag를 누락하는 문제가 일부 점수를 낮춘다고 보고한다. 이 결과에는 시각적 추론 능력과 출력 형식의 문제가 함께 반영된다.

![Figure 13. 능력 영역별 평균 점수와 output speed 요약](/assets/img/2026-12-01-DiffusionGemma/fig-13-benchmark-summary.png)

Figure 13은 영역별 benchmark 점수의 단순 평균이다. 해당 영역의 모든 benchmark를 완료하지 못한 모델은 bar를 생략한다. 따라서 비어 있는 bar를 0점으로 읽으면 안 된다. Natural2Code와 HiddenMath는 내부 평가이므로 외부에서 그대로 재현할 수 있는 공개 benchmark와도 구분해야 한다.

다른 open-weight diffusion 모델과의 비교도 task별로 읽어야 한다. GPQA에서 TD는 LLaDA의 68.7, Nemotron의 47.0보다 높은 73.2를 얻고, LiveCodeBench에서는 39.4, 28.6보다 높은 69.1을 얻는다. 반면 AIME는 LLaDA가 80.0으로 DiffusionGemma의 69.1보다 높다. 모델 크기와 평가 coverage도 서로 다르다.

### **약 1,500 TPS는 어떤 평균인가**

Table 3의 7개 benchmark 평균에서 DiffusionGemma TD는 **1,479 TPS**, **19.74 TPF**이고, 원본 Gemma 4 MTP는 **303 TPS**, **1.40 TPF**다. 평균 TPS 비율로는 MTP baseline 대비 약 **4.88배**다. 본문 inference 분석에서 보고한 MTP 없는 Gemma 4 AR의 비교값은 204 TPS다.

Gemma 4 MTP의 TPS·TPF는 SPEED-Bench로 측정해 보고한 값이다.

별도의 고정 길이 inference 분석에서는 평균 13.56ms의 diffusion step과 19.74 TPF를 결합해 다음처럼 계산한다.

$$
\mathrm{TPS}\approx\frac{19.74}{0.01356}\approx1{,}456
$$

- $0.01356$: 해당 고정 길이 조건에서 측정한 forward 시간, 단위는 초

1,456은 이 조건으로 계산한 throughput이고, 1,479는 benchmark별 측정값을 평균한 값이다. 입력·출력 길이와 실제 수렴 step 수가 달라지므로 수치가 정확히 일치하지 않는다.

TPS는 prefill을 제외한다. 또한 초당 token을 많이 출력하는 것과 사용자가 최종 답을 받는 시간은 출력 길이에 의해 달라진다. Table 3의 thinking 출력 길이는 TD가 평균 4,001 token, Gemma 4가 7,207 token이다. **한 token을 빠르게 생성하는 효과와 적은 token을 생성하는 효과**가 응답 완료 시간에 함께 작용한다.

<details><summary>평균 token 수를 평균 TPS로 나누면 평균 latency가 되는가?</summary>
  <div markdown="1">

개별 sample에서는 생성 시간과 token 수, TPS가 연결되지만 평균을 낸 뒤에는 비율이 보존되지 않는다.

$$
\frac{1}{M}\sum_{j=1}^{M}\frac{T_j}{S_j}
\neq
\frac{\frac{1}{M}\sum_{j=1}^{M}T_j}
{\frac{1}{M}\sum_{j=1}^{M}S_j}
\quad\text{일반적으로}
$$

- $M$: sample 수
- $T_j$: sample $j$의 출력 token 수
- $S_j$: 해당 sample의 TPS

논문 Table 4는 benchmark 안의 sample별 latency metric을 평균한다. 따라서 평균 token 수와 평균 TPS로 별도의 평균 latency를 만들어 비교하기보다 표의 직접 측정값을 읽는 편이 정확하다.

예를 들어 TD thinking의 GPQA는 5,647 token, 1,207.8 TPS, 4.68초이고, LiveCodeBench는 7,534 token, 1,278.3 TPS, 5.89초다. IFEval non-thinking은 출력이 239 token으로 짧지만 732.1 TPS다. 마지막 canvas의 낭비와 task별 수렴 차이가 token 효율에 영향을 준다.

  </div>
</details>

<br>

### **SFT만으로 빠르게 Sampling할 수 있는가**

![Figure 9. SFT와 SD·RL의 성능·TPF·출력 길이·전체 forward 비교](/assets/img/2026-12-01-DiffusionGemma/fig-09-sdrl-pareto.png)

Figure 9는 GPQA-Diamond와 LiveCodeBench-v6 thinking 결과를 3개 seed로 평가한다. SFT는 최대 step을 48에서 192까지 바꾸고, SD·RL은 기본 48-step sampler를 사용한다.

SD·RL 이후에는 두 benchmark의 결합 점수가 약 **10point 상승**하고, TPF는 약 **5에서 20 부근**으로 올라간다. 출력 길이도 SFT 대비 거의 절반으로 줄어들어 전체 forward가 함께 감소한다.

SFT를 기본 48-step sampler로 평가한 점에서는 effective step이 작지만 점수도 낮다. 모델이 반복 loop에 빠지면 확률 분포가 뾰족해져 adaptive stopping이 너무 일찍 작동할 수 있기 때문이다. **적은 step 자체를 성공으로 평가하면 이 실패를 구분할 수 없다.**

![Figure 10. Adaptive stopping과 temperature annealing을 끈 상태의 최대 denoising step 수와 성능](/assets/img/2026-12-01-DiffusionGemma/fig-10-steps-vs-quality.png)

Figure 10은 최종 모델에서 early stopping을 끄고 temperature를 1로 고정한 결과다. 빨간 선은 thinking, 파란 선은 non-thinking이다. 두 mode 모두 적은 step에서 성능이 빠르게 올라가고, 48 부근 이후에는 개선 폭이 작아진다. 논문 본문의 설명에서는 SFT checkpoint가 192 step까지 개선되는 것과 이 조기 포화를 대비한다.

따라서 최종 모델의 48은 임의로 추론 횟수만 잘라낸 결과가 아니다. **적은 step에서 수렴하도록 학습된 모델과 sampler의 조합**에 해당한다. 반대로 SD·RL이 짧은 trajectory에 특화되므로, step을 계속 늘린다고 성능이 비례해서 오르지는 않는다.

### **동시 사용자가 많아져도 이득이 유지되는가**

![Figure 12. Batch size에 따른 사용자당 TPS와 전체 throughput의 관계](/assets/img/2026-12-01-DiffusionGemma/fig-12-throughput.png)

Figure 12는 PG-19에서 입력 4,096 token·출력 1,024 token, H100·FP8 조건으로 비교한다. MTP draft length는 4다.

작은 batch에서는 DiffusionGemma의 사용자당 TPS와 전체 throughput이 모두 높다. 하지만 동시 요청이 약 32개인 부근부터 AR 모델이 전체 throughput에서 유리해지기 시작한다.

AR도 batch가 커지면 읽어온 weight를 여러 요청에 재사용해 GPU를 더 잘 활용한다. Diffusion은 token당 더 많은 연산을 사용하므로, memory-bound 상황에서 얻던 상대적인 이득이 줄어드는 것으로 이해할 수 있다.

이 실험은 batch size 1보다 큰 경우를 별도로 최적화하지 않은 구현이다. 실제 traffic의 길이 분포·동적 batching·latency 목표를 모두 반영한 serving 평가까지 제시한 것은 아니다.

<details><summary>Mercury 2보다 빠르다는 비교는 어떻게 측정했는가?</summary>
  <div markdown="1">

Mercury 2는 공개 API를 사용하므로, 같은 GPU에서 동일 코드로 forward 시간을 측정하지 못한다. 논문은 OpenRouter 응답의 token 수와 총 소요시간을 이용해 다음 모형을 non-negative least squares로 적합한다.

$$
T_{\mathrm{request}}
=\alpha T_{\mathrm{prefill}}
+\beta T_{\mathrm{output}}
+\gamma,
\qquad
\mathrm{TPS}_{\mathrm{estimate}}=\frac{1}{\beta}
$$

- $T_{\mathrm{prefill}}$: cache hit을 뺀 새 입력 token 수
- $T_{\mathrm{output}}$: thinking과 answer를 합친 출력 token 수
- $\alpha,\beta$: 입력·출력 token당 추정 시간
- $\gamma$: network 등 요청별 상수 overhead

Task별로 적합한 TPS를 산술 평균한다. Table 3의 7개 benchmark에서는 high effort 600 TPS, medium effort 547 TPS다. Figure 1의 2개 benchmark 비교에서는 high effort가 489 TPS다.

일부 sample은 thinking loop에 빠져 50,000 token 한도를 소진하며 유효한 답을 반환하지 않는다. 이 sample들이 추정 TPS를 유리하게 만드는 outlier라고 논문도 설명한다.

따라서 이 값은 해당 API 경로와 평가 workload의 추정치다. Hardware와 precision을 맞춘 Gemma 4 비교와 같은 통제 수준으로 읽을 수는 없다.

  </div>
</details>

<br>

### **Downstream Fine-Tuning과 Sudoku**

공개 fine-tuning 도구는 causal encoder와 diffusion decoder의 loss를 함께 사용한다. 이는 앞에서 설명한 기본 변환 SFT 식과 구분해서 읽을 필요가 있다.

Encoder는 prompt와 clean response 전체를 causal하게 읽으며 next-token loss를 계산한다. Decoder는 response의 canvas 하나를 균등하게 골라 noise를 넣고 복원한다. Decoder가 읽는 KV cache는 prompt와 선택한 canvas보다 앞쪽의 clean history로 제한한다.

$$
\begin{aligned}
\mathcal{L}_{\mathrm{enc}}
&=-\frac{1}{P+KC}
\sum_{j=1}^{P+KC}
\log p_\theta(x^j\mid x^{<j}),\\
\mathcal{L}_{\mathrm{dec}}
&=-\frac{1}{C}
\sum_{i=1}^{C}
\log p_\theta(x_0^i\mid x_t,z_t,H),\\
\mathcal{L}_{\mathrm{downstream}}
&=\mathcal{L}_{\mathrm{enc}}+\mathcal{L}_{\mathrm{dec}}.
\end{aligned}
$$

- $P$: prompt token 수
- $K,C$: 학습 sequence의 canvas 수와 canvas 길이
- $\mathcal{L}_{\mathrm{enc}}$: prompt와 response를 포함한 causal next-token loss
- $\mathcal{L}_{\mathrm{dec}}$: sampled canvas에 대한 denoising loss

Batch의 50%는 이전 forward에서 계산한 self-conditioning을 쓰고, 나머지 50%는 $z_t=0$으로 학습한다. LoRA는 attention projection뿐 아니라 MLP gate, MoE router와 self-conditioning block 등 모든 linear operation에 적용한다.

![Figure 14. Sudoku에서 LoRA rank에 따른 puzzle-level accuracy](/assets/img/2026-12-01-DiffusionGemma/fig-14-sudoku-lora.png)

![Table 5. Sudoku fine-tuning 전후 accuracy와 effective denoising steps](/assets/img/2026-12-01-DiffusionGemma/table-05-sudoku.png)

Held-out 4,096개 Sudoku puzzle에서 base 모델은 **0%**, rank 8 LoRA 모델은 **84.40%**의 puzzle-level accuracy를 얻는다. Effective denoising steps는 **40.65에서 10.72로 감소**한다. 해당 LoRA의 trainable parameter는 약 8M이며, 제시한 최소 학습 환경은 **A100 80GB 2장**이다.

Figure 14의 y축 label은 Accuracy (%)이지만 tick은 0.6–0.9의 비율로 표기되어 있다. 그림의 0.84 부근은 약 84%의 성공률로 읽는다.

0%를 모든 Sudoku 추론 능력이 전혀 없다는 의미로 읽을 수는 없다. 부록의 실패 예시에서는 base 모델이 정해진 출력 형식을 따르지 못하고 thought channel에서 잘못된 grid를 만든다. 성능 개선에는 task 해결과 함께 **정답 grid를 요구한 channel·형식으로 출력하는 학습**이 포함된다.

Task 적응이 항상 denoising 속도를 높이는 것도 아니다. PubMedQA의 rank 4 LoRA에서는 설명문 BLEU가 **10.76에서 20.67**로 높아지는 동시에 EDS가 **18.09에서 31.57로 증가**한다. 새로운 task의 품질 개선과 수렴 비용을 함께 평가해야 한다.

### **Canvas 안에서 답을 다시 고칠 수 있는가**

![Figure 15. 산술 문제의 앞쪽 답이 denoising 중 바뀌는 self-correction 예시](/assets/img/2026-12-01-DiffusionGemma/fig-15-self-correction.png)

Figure 15는 답을 먼저 쓰고 풀이를 나중에 쓰라는 산술 문제다. 두 모델 모두 non-thinking mode를 사용한다.

AR 모델은 처음에 잘못된 답 $-1$을 출력한 뒤, 풀이 중 $-25$를 계산하고 뒤에 정정 문장을 덧붙인다. DiffusionGemma의 trajectory에서는 앞쪽 답이 $-1$, $-15$를 거쳐 $-25$로 바뀌며 5 step에서 수렴한다.

이 예시는 현재 canvas 안에서 답과 풀이가 함께 수정될 수 있음을 보여준다. 선택된 한 예시의 성공률을 전체 reasoning benchmark의 우수성으로 확대할 수는 없지만, **이미 출력 방향을 정한 앞쪽 위치도 아직 수정할 수 있다**는 생성 방식의 차이를 확인할 수 있다.

## **Conclusion**

DiffusionGemma는 기존 Gemma 4의 가중치를 재사용해 256-token canvas를 복원하는 text diffusion 모델을 만든다. Context는 causal하게 cache에 쌓고, 현재 canvas는 bidirectional attention과 self-conditioning으로 반복 수정한다.

속도 이득에는 세 요소가 함께 작용한다. **적은 step에서 수렴하도록 하는 SD·RL**, **불필요한 step을 줄이는 sampler**, **한 forward의 실제 비용을 낮추는 GPU 구현**이다. 적은 forward로 생성하는 것에 더해 출력 길이도 짧아져 완료 시간이 줄어든다.

### **Limitations**

- 원본 Gemma 4 대비 수학·지식·코드·agent task의 절대 성능 손실이 남는다.
- 짧은 출력과 few-step 생성에 특화되어 긴 reasoning으로 얻을 수 있는 이득을 일부 포기한다.
- 빠른 sampling에서 token repetition이 드물게 남으며, 낮은 entropy 자체는 정답을 보장하지 않는다.
- 현재 canvas 이전의 block은 고정되므로, bidirectional self-correction의 범위가 제한된다.
- 높은 batch에서의 throughput과 실제 traffic 환경은 추가 검증이 필요하다.
- SD·RL의 세부 objective와 일부 학습 설정은 충분히 공개되지 않아 전체 recipe를 그대로 재현하기 어렵다.

이 논문에서 살펴볼 설계 관점은 **생성 token당 연산량을 늘리더라도, 반복적인 메모리 접근과 순차 forward를 줄여 작은 batch의 지연을 낮출 수 있다는 것**이다. 이를 평가할 때는 병렬 token 수, 유효 TPF, forward 비용, 출력 길이와 최종 task 성능을 함께 봐야 한다.
