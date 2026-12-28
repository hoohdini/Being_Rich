# Being Rich

주식 자동매매 전략을 같은 조건에서 비교하고, 강화학습을 논문과 함께 단계별로 붙여 가는 프로젝트입니다.
지금은 **백테스트와 기준 전략**까지 있고, 주문 기능은 없습니다. 공부 순서는 [STUDY.md](STUDY.md)에 있습니다.

## 실행

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q

python main.py 069500 --tax 0      # KODEX 200 (국내 ETF는 거래세 없음)
python main.py 005930              # 삼성전자
python main.py BTC/KRW --start 2015-01-01 --tax 0 --fee 0.0005
```

## 구성

| 파일 | 역할 |
| --- | --- |
| `main.py` | 일봉을 받아 전략 비교표 출력 |
| `strategies.py` | 전략 모음. 함수를 만들고 `STRATEGIES`에 한 줄 추가하면 비교에 포함 |
| `backtest.py` | 체결·비용 계산, 성과지표 |
| `exp_ma_sweep.py` | 이동평균 20개 조합으로 과적합을 확인하는 실험 |
| `export_dashboard.py` | 대시보드에 쓰는 데이터 생성 |
| `test_backtest.py` | 미래참조, 비용, 지표 검사 |

## 백테스트 규칙

- t일 종가까지 보고 결정하고 t+1일 시가에 체결합니다.
- 매도할 때 거래세 0.20%가 붙습니다. 2026년 코스피·코스닥 세율을 과거에도 똑같이 적용합니다.
- 수수료 0.015%와 슬리피지 0.05%는 가정값입니다. 본인 증권사 수수료로 바꿔 쓰세요.
- 국내 ETF 시세(네이버)는 분배금이 반영된 수정주가이고, 개별 주식은 배당이 빠져 있습니다. 그래서 ETF와 개별 주식의 수익을 바로 비교하면 안 됩니다.
- 호가 단위, 유동성, 정수 주식 수, 무위험수익률은 반영하지 않습니다.
- `Sharpe_SE`는 Sharpe의 근사 표준오차입니다. 전략 하나의 불확실성이며, 두 전략의 우열은 같은 날짜끼리 짝지은 차이를 부트스트랩해서 판단합니다.

## 키 관리

이 레포는 공개 상태입니다. 증권사 앱키와 계좌번호는 `.env`에만 두고 커밋하지 마세요(`.gitignore`에 등록됨).

투자 조언이 아니며, 백테스트 성과는 미래 수익을 보장하지 않습니다.
