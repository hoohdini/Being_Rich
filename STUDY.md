# 공부 로드맵

단계마다 이론을 읽고, 논문 한 편을 읽고, 이 레포에 하나를 구현합니다. 완료 기준을 채우면 다음으로 갑니다.

교재는 Sutton & Barto, *Reinforcement Learning: An Introduction* 2판입니다(아래 S&B). [저자 공개 PDF](http://incompleteideas.net/book/the-book-2nd.html)

## 0단계. 평가 방법 (지금 코드)

RL을 붙이기 전에 "이겼다"를 어떻게 판정할지 정합니다.

- **논문**: Moskowitz, Ooi, Pedersen (2012), [Time Series Momentum](https://papers.ssrn.com/abstract=2089463)
- **논문**: Bailey, López de Prado (2014), [The Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551)
- **구현**: 실제 데이터로 `main.py` 실행. 개발 구간에서 이동평균 기간을 20가지 바꿔 보고, 가장 좋은 값이 검증 구간에서 어떻게 되는지 기록
- **답할 질문**
  1. 연율 Sharpe의 표준오차가 대략 `1/√(연수)`인 이유는? 진짜 Sharpe가 0.5인 전략을 0과 구분하려면 몇 년이 필요한가? (단일 검정, 5% 수준에서 약 15년)
  2. 20개를 시도해서 고른 최고 Sharpe는 왜 부풀려지는가?
- **완료 기준**: 위 두 질문에 자기 데이터의 숫자로 답할 수 있다

## 1단계. 정책을 직접 최적화하기

트레이딩에서는 정책 경사가 가치함수보다 먼저 배우기 쉽습니다. 보상을 미분해 정책을 바로 고치면 되기 때문입니다.

- **이론**: S&B 3장(MDP), 13장(정책 경사)
- **논문**: Moody, Saffell (1998), [Reinforcement Learning for Trading](https://papers.nips.cc/paper/1998/hash/4e6cd95227cb0c280e99a195be5f6615-Abstract.html). 확장판은 *Learning to Trade via Direct Reinforcement* (IEEE TNN, 2001)
- **구현**: 직전 포지션을 입력으로 받는 선형 정책을 NumPy로 작성해 비용 차감 Sharpe를 최대화. 먼저 자기상관을 심은 합성 데이터에서 규칙을 찾아내는지 확인한 뒤 실제 데이터로
- **답할 질문**
  1. 내 주문이 가격을 움직이지 않고 거래비용도 0이면, 이 문제에 굳이 RL이 필요한가?
  2. 비용이 생기면 왜 직전 포지션이 상태에 들어가야 하는가?
- **완료 기준**: 합성 데이터에서는 이기고, 랜덤워크에서는 이기지 못한다
- **결과 (2026-12-29)**: 기준 통과. 채점용 가짜 시장 40개에서 보유 대비 Sharpe 차이가 추세를 심으면 +0.86±0.21, 추세가 없으면 -0.19±0.09. 실제 시세에서는 보유를 이기지 못했다(아래 기록).
  시드 10개가 거의 같은 답으로 모여서, 학습이 덜 된 탓은 아니다. 설정은 연습용 시장 10개로만 확인한 뒤 고정했다

## 2단계. 가치 기반 방법

- **이론**: S&B 6장(TD 학습), 9~10장(함수 근사)
- **논문**: Mnih et al. (2013), [Playing Atari with Deep Reinforcement Learning](https://arxiv.org/abs/1312.5602)
- **논문**: Zhang, Zohren, Roberts (2019), [Deep Reinforcement Learning for Trading](https://arxiv.org/abs/1911.10107)
- **구현**: 보유/현금 두 행동의 표 기반 Q-learning, 그다음 DQN. 보상에 변동성 스케일링 적용 전후 비교
- **답할 질문**: 게임은 새 에피소드를 계속 만들 수 있지만 주가 기록은 하나뿐이다. 경험 재사용이 과적합으로 바뀌는 지점은 어디인가?
- **완료 기준**: 1단계 정책과 같은 표에 나란히 올라간다

## 3단계. PPO와 재현성

- **이론**: S&B 13장의 actor-critic
- **논문**: Schulman et al. (2017), [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- **논문**: Henderson et al. (2018), [Deep Reinforcement Learning that Matters](https://arxiv.org/abs/1709.06560)
- **구현**: Gymnasium 환경으로 감싸고 기존 PPO 라이브러리 사용. 시드 10개 이상을 돌려 최고값이 아니라 분포를 보고
- **완료 기준**: 시드 간 표준편차를 함께 적고도 기준 전략과의 차이를 말할 수 있다

## 4단계. 비판적으로 다시 읽기

- **논문**: Gort et al. (2022), [DRL for Cryptocurrency Trading: Practical Approach to Address Backtest Overfitting](https://arxiv.org/abs/2209.05559)
- **논문**: Lee (2026), [RL-Based Stock Selection and Trading Using KOSPI 200 Constituents](https://www.mdpi.com/2076-3417/16/22/11509)
- **조망**: Hambly, Xu, Yang (2021), [Recent Advances in Reinforcement Learning in Finance](https://arxiv.org/abs/2112.04553)
- **구현**: 지금까지의 모든 시도 횟수를 넣어 Deflated Sharpe Ratio 계산
- **답할 질문**: KOSPI 200 논문은 같은 날 종가 체결을 가정하고 반복 실행이 없다. 이 레포의 규칙으로 다시 하면 무엇이 달라지는가?

## 5단계. 모의투자

- **구현**: 한국투자증권 [Open API](https://github.com/koreainvestment/open-trading-api)의 모의투자 환경에 연결. 하루 최대 주문 금액, 손실 한도, 중복 주문 방지, 강제 정지를 주문 코드보다 먼저 작성
- **완료 기준**: 몇 달간의 모의 체결가와 백테스트 가정(슬리피지)의 차이를 측정했다. 실제 돈은 그다음에 판단

## 지킬 것

1. 전략 선택은 개발 구간에서만 합니다. 검증 구간은 단계가 끝날 때 한 번 봅니다.
2. 시도한 설정은 실패한 것까지 아래에 적습니다. 4단계 계산에 필요합니다.

| 날짜 | 전략·설정 | 종목 | 개발 Sharpe | 메모 |
| --- | --- | --- | --- | --- |
| 2026-12-28 | 이동평균 20/60, 시계열모멘텀 252일 | 069500 | 0.27 / 0.16 (보유 0.48) | 검증 0.65 / 0.60 (보유 0.62). 차이의 부트스트랩 95% 구간에 모두 0 포함 |
| 2026-12-28 | 이동평균 20개 조합 (`exp_ma_sweep.py`) | 069500 | 1등 20/40: 0.56 (보유 0.46) | 검증 0.33, 20개 중 20위. 순위상관 0.12, 섞은 가격 대비 p=0.415 |
| 2026-12-28 | 이동평균 20개 조합 (`exp_ma_sweep.py`) | 005930 | 1등 20/40: 0.96 (보유 0.72) | 검증 0.68, 20개 중 10위. 순위상관 -0.10, 섞은 가격 대비 p=0.052 |
| 2026-12-29 | RRL, 특징 4개와 어제 비중, 시드 10개 평균 (`exp_rrl.py`) | 069500 | 학습 0.69 (보유 0.49) | 검증 0.37 (보유 0.62), 차이의 95% 구간 -0.73~+0.24 |
| 2026-12-29 | RRL, 같은 설정 (`exp_rrl.py`) | 005930 | 학습 0.90 (보유 0.66) | 검증 0.61 (보유 0.53), 차이의 95% 구간 -0.37~+0.49 |

`exp_ma_sweep.py`는 모든 조합을 201번째 거래일부터 비교하므로 보유 Sharpe가 `main.py`와 조금 다릅니다.
