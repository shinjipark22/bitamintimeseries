# XAI Project : 의료 수면데이터 중심으로

Explainable AI(XAI) 관점에서 수면 데이터를 다룬다. 블랙박스 문제가 있던 의료 딥러닝 모델을 XAI로 분석하고, 해석가능성이 높은 머신러닝 모델로 같은 문제를 풀어 의료 도메인에 맞는 설명을 붙인다. 목표는 모델 성능, 해석 가능성, 경량화와 단순화 세 가지다.

## 구조

![image](https://github.com/user-attachments/assets/2ab21a7d-fb10-460c-a7d1-e5d734b279e2)

- 수면 단계 예측: 딥러닝 기반 블랙박스 모델 예측 및 XAI, 머신러닝 기반 예측 및 XAI
- 수면 장애 탐지: 딥러닝 기반 장애 탐지 및 XAI, 머신러닝 기반 장애 탐지 및 XAI
- 수면 패턴 클러스터링

데이터는 Sleep-EDF와 ISRUC-Sleep-EDF를 썼다.

## 결과

| 과제 | 모델 | 지표 | 값 |
|---|---|---|---:|
| 수면 장애 탐지 (ML) | RandomForest, 상위 5개 하이브리드 특징 | F1 / Precision / Recall | 0.913 / 0.955 / 0.875 |
| 수면 장애 탐지 (ML) | 같은 모델 | AUC | 0.963 |

값은 `SleepAnomaly_ML/ForGithub/model.ipynb`의 출력이다.

## 내 역할

수면 장애 탐지와 MiniRocket을 쓴 수면 단계 예측 실험을 맡았다. 장애 탐지는 RandomForest로 모델을 만들고 SHAP으로 특징 기여도를 분석해 상위 5개 특징만 남긴 경량 모델로 줄였다 (`SleepAnomaly_ML/`).

## 구조와 설계 결정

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

Python, PyTorch, scikit-learn, SHAP, pandas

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
