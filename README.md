# XAI Project : 의료 수면데이터 중심으로

Explainable AI(XAI) 관점에서 수면 데이터를 다룬다. 블랙박스 문제가 있던 의료 딥러닝 모델을 XAI로 분석하고, 해석가능성이 높은 머신러닝 모델로 같은 문제를 풀어 의료 도메인에 맞는 설명을 붙인다. 목표는 모델 성능, 해석 가능성, 경량화와 단순화 세 가지다.

## 구조

![image](https://github.com/user-attachments/assets/2ab21a7d-fb10-460c-a7d1-e5d734b279e2)

- 수면 단계 예측: 딥러닝 기반 블랙박스 모델 예측 및 XAI, 머신러닝 기반 예측 및 XAI
- 수면 장애 탐지: 딥러닝 기반 장애 탐지 및 XAI, 머신러닝 기반 장애 탐지 및 XAI
- 수면 패턴 클러스터링

데이터는 Sleep-EDF와 ISRUC-Sleep-EDF를 썼다.

## 결과

수면 이상 탐지(ML)는 세 가지 접근을 비교했다. 정상군 10명, 비정상군 100명의 Sleep-EDF 데이터를 쓰고 정상군은 증강했다.

| 접근 | 입력 | Accuracy | AUC | F1 | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| RandomForest 단독 | 모든 특징 | 0.9908 | 0.9953 | 0.9909 | 0.9827 | 0.9993 |
| MiniRocket + RandomForest | MiniRocket 특징 10,000개 | 0.9498 | 0.9917 | 0.9484 | 0.9847 | 0.9146 |
| RandomForest + 특징 선택 (초경량) | Hypnogram 특징 6개 | 0.9245 | 0.9626 | 0.9130 | 0.9545 | 0.8750 |

초경량 모델의 값은 `SleepAnomaly_ML/ForGithub/model.ipynb` 출력(기본 임계값)이고, 나머지 둘은 발표 자료(BITAmin 2025-1 시계열 1조)의 결과 요약이다. 초경량 모델의 대리 트리(surrogate tree)는 F1 0.879다.

수치는 조심해서 읽어야 한다. 초경량 모델의 검증 데이터는 53건으로 적고, 증강한 데이터를 나누지 않은 채 학습과 검증을 섞었으며, 특징 6개도 전체 데이터를 보고 골랐다. 앞의 두 접근은 이 저장소의 노트북으로 재현되지 않는다. 다시 한다면 사람 단위로 먼저 나누고 학습 데이터만 증강한다.

## 내 역할

수면 이상 탐지의 머신러닝 모델을 맡았다. RandomForest 단독 모델, MiniRocket으로 시계열 특징을 뽑아 RandomForest에 넣는 경량 모델, Hypnogram 특징만 쓰는 초경량 모델을 만들고 SHAP과 permutation importance로 해석했다 (`SleepAnomaly_ML/`).

## 구조와 설계 결정

이상 탐지 모델로 RandomForest를 고른 이유는 세 가지다. 트리 분기로 어떤 특징과 기준값이 예측을 갈랐는지 볼 수 있고, 여러 트리를 독립으로 학습해 과적합이 적으며, Hypnogram처럼 라벨 정밀도와 양이 제한된 작은 데이터에서도 성능이 안정적이다.

MiniRocket은 길이 9의 고정 커널 84개와 dilation 32개로 시계열을 곱셈 없이 벡터화한다. 커널·dilation·bias 조합으로 특징 10,000개를 만들어 RandomForest에 넣었다. 단독 RandomForest보다 F1이 0.04 낮지만 특징 추출이 빨라 경량화에 유리하다. permutation importance로 어떤 커널 출력이 예측을 좌우했는지, 입력 구간을 마스킹해 어떤 시점이 중요한지 확인했다.

초경량 모델은 Hypnogram에서 임상 지표(총 수면 시간, 수면 효율, REM 잠복기, 각성 횟수 등)를 뽑아 쓴다. 상관계수 0.9 이상인 특징 쌍은 target과 상관이 낮은 쪽을 지워 다중공선성을 없애고, permutation importance와 Gini importance를 곱한 값으로 최종 6개 특징만 남겼다. 트리 기반이라 규칙으로 바꿀 수 있고, 모바일 기기에서 모을 수 있는 데이터만 써서 on-device 처리가 가능하다.

수면 단계 예측 딥러닝은 네 가지 구조를 실험했다.

- 실험 1: BiLSTM + Attention

![image](https://github.com/user-attachments/assets/de5ea29c-a82d-4443-b1f1-ae8bdb9b07ff)

- 실험 2: Cross Attention with BiGRU

![image](https://github.com/user-attachments/assets/1aa79b7c-9b26-460a-8415-3095e1f2dc1e)

- 실험 3: CNN + TCN + Attention

![image](https://github.com/user-attachments/assets/e7d28355-29c7-41ea-9fb3-d9f918c2e16e)

- 실험 4 (최종 선택): 5 CNN + Linear Classifier

블랙박스 딥러닝으로도 수면 단계를 예측할 수 있고, 머신러닝으로도 해석 가능성과 경량화를 지키면서 좋은 성능을 낸다. 헬스케어의 신뢰도 이슈를 머신러닝과 딥러닝으로 함께 다루면 경제성까지 고려할 수 있다.

## 기술 스택

Python, PyTorch, scikit-learn, MiniRocket, SHAP, pandas

## 프로젝트 정보

| 기수 | 팀원 |
|------|------|
| 15기 | 김가원, 박신지, 김범준, 이지영, 김나연 |

기간은 2025.03.03 ~ 2025.05.28이다.

```
SleepStage_DL/      # 딥러닝 기반 수면단계 예측 및 분석 실험
SleepStage_ML/      # 머신러닝 기반 수면단계 예측 및 분석 실험
SleepAnomaly_DL/    # 딥러닝 기반 수면장애 예측 및 분석 실험
SleepAnomaly_ML/    # 머신러닝 기반 수면장애 예측 및 분석 실험
SleepPattern/       # 수면패턴 클러스터링 실험
```
