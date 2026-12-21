# SPRINT Implementation

**LLM이 예측한 사용자 의도(Intent)는 실제 세션 기반 추천 성능 향상에 얼마나 기여할까?**

[SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation (Lee et al., SIGIR 2026)](https://doi.org/10.1145/3805712.3809756)을 기반으로 진행한 학부연구생 프로젝트다. Beauty 데이터셋에서 SASRec과 SPRINT의 성능을 재현하고, 구성 요소별 기여도와 세션 길이에 따른 성능 차이를 분석했다. 이후 의도 정보를 결합하는 방식을 변경하여 추가 실험을 수행하고, 예측된 의도가 실제 추론 과정에서 활용되는지도 확인했다.

논문 저자가 제공한 모델 코드와 전처리 데이터는 그대로 활용했다. 재현 실험 흐름, Ablation Study, 세션 길이별 평가, 결합 방식 확장 및 의도 활성화 분석은 별도로 구성했다.

## 실험 결과

Beauty 데이터셋에서 SASRec을 Backbone으로 사용했으며, Seed 0–4에 대해 전체 아이템을 대상으로 추천 성능을 평가했다. 모델은 Validation HR@20에 따라 선정했다. 아래 결과는 5개 Seed의 평균 ± 표본 표준편차(%)다.

| 실험 조건 | HR@20 ↑ | NDCG@20 ↑ |
| --- | ---: | ---: |
| A0 SASRec | 6.24 ± 1.49 | 2.74 ± 0.62 |
| A1 Full SPRINT | 6.75 ± 0.97 | 2.80 ± 0.52 |
| A2 w/o Self | 6.84 ± 0.97 | **2.98 ± 0.44** |
| A3 w/o Neighbor | 6.97 ± 0.83 | 2.78 ± 0.39 |
| A4 w/o Collaborative | 6.58 ± 0.62 | 2.78 ± 0.41 |
| A5 w/o Intent Fusion | 5.29 ± 1.83 | 2.20 ± 0.62 |
| A6 w/o Hard Negative | 6.02 ± 2.00 | 2.40 ± 0.88 |
| B1 Global | 6.62 ± 1.58 | 2.66 ± 0.73 |
| B2 Length | 6.92 ± 0.93 | 2.79 ± 0.65 |
| B3 Confidence | 6.49 ± 1.27 | 2.70 ± 0.76 |
| B4 Length + Confidence | 6.37 ± 1.15 | 2.59 ± 0.62 |
| C0 Backbone Residual | 6.41 ± 0.95 | 2.70 ± 0.54 |
| C1 B2 w/o Self | 6.41 ± 0.90 | 2.67 ± 0.25 |
| C2 Intent-only Global | 6.97 ± 1.28 | 2.71 ± 0.56 |
| C3 Intent-only Length | **7.18 ± 0.84** | 2.94 ± 0.46 |
| C4 Intent-only Confidence | 7.01 ± 0.98 | 2.73 ± 0.56 |
| C5 Intent-only Length + Confidence | 6.71 ± 1.34 | 2.72 ± 0.42 |

- Full SPRINT는 SASRec 대비 HR@20이 약 8.3%, NDCG@20이 약 2.3% 상대적으로 향상되었으나 논문의 Beauty 성능에는 미치지 못했다.
- C3는 Full SPRINT 대비 HR@20이 약 6.4% 상대적으로 향상되었으며, A2는 가장 높은 NDCG@20을 기록했다.
- 다만 C1–C5 중 Validation 기준으로 선정된 모델은 C5다. 따라서 C3의 Test 성능은 탐색적인 관측 결과이며, 최종 모델의 통계적 우위를 의미하지 않는다.

### 세션 길이별 성능

Test Set의 465개 세션을 추천 시점까지의 입력 아이템 수에 따라 세 그룹으로 구분했다. Target Item과 Padding은 길이에 포함하지 않았다. 아래 수치는 5개 Seed의 평균(%)이다.

| 세션 길이 | 세션 수 | SASRec HR@20 | SPRINT HR@20 | C3 HR@20 | SASRec NDCG@20 | SPRINT NDCG@20 | C3 NDCG@20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–3 | 345 | 7.59 | 7.30 | 7.94 | 3.34 | 2.77 | 2.96 |
| 4–6 | 95 | 1.68 | 5.26 | 4.84 | 0.74 | 2.54 | 2.51 |
| 7 이상 | 25 | 4.80 | 4.80 | 5.60 | 2.14 | 4.21 | 4.29 |

짧은 세션에서 LLM 기반 의도의 효과가 크게 나타날 것이라는 초기 가설은 SASRec과 Full SPRINT의 비교에서 지지되지 않았다. 오히려 중간 길이 세션에서 추천 성능 개선 폭이 크게 나타났다. 긴 세션은 표본 수가 적어 결과 해석에 주의해야 한다.

### 의도 활성화 진단

추론 시점에 실제로 선택된 의도 개수와 Intent Guidance의 norm을 확인하고, 같은 체크포인트에서 Intent Guidance를 0으로 설정한 뒤 추천 순위를 다시 비교했다.

| 진단 항목 | 관측 결과 |
| --- | ---: |
| 모델·Seed·세션 평가 조합 (12개 모델 × 5개 Seed × 465개 세션) | 27,900 |
| 선택된 예측 의도 | 0 |
| Intent Guidance 제거 후 Target 순위 변화 | 0 |

평가한 체크포인트에서는 sigmoid score 0.5 기준을 넘는 예측 의도가 없었으며, Guidance를 제거해도 순위가 달라지지 않았다. 따라서 성능 변화를 추론 단계의 의도 결합 효과로 단정하기 어렵다. Backbone Residual과 학습 시점의 의도 지도 신호가 영향을 미쳤을 가능성이 있으며, 추가 검증이 필요하다. 이 결과는 해당 체크포인트와 Test Set에 한정된다.

세부 실험 결과는 [results](results/README.md)에서 확인할 수 있다.

## 실험 방법

### 1. 논문 재현 및 Ablation Study (A0–A6)

SASRec과 Full SPRINT를 비교한 뒤 다음 구성 요소를 제거하면서 성능 변화를 분석했다.

| 실험 | 변경 사항 |
| --- | --- |
| A0–A1 | SASRec과 Full SPRINT 비교 |
| A2–A3 | Self-enrichment 및 Neighbor-enrichment를 각각 제거 |
| A4 | Self와 Neighbor enrichment 모두 제거 |
| A5 | Intent-guided Residual을 제거하되 Predictor Supervision은 유지 |
| A6 | Hard Negative 제거 |

### 2. Adaptive Residual Fusion (B1–B4)

기존 SPRINT의 Residual 전체에 학습 가능한 가중치 α를 적용했다. 모든 세션에 같은 가중치를 쓰는 방식, 세션 길이 기반 방식, 예측 의도의 Confidence 기반 방식, 두 정보를 활용하는 방식으로 구분하여 비교했다.

```text
기존 결합: H + Dropout(LayerNorm(G + last))
B1–B4:    H + α · Dropout(LayerNorm(G + last))
```

H는 Backbone의 기존 세션 표현, G는 Intent Guidance, last는 마지막 위치의 Backbone 표현을 뜻한다. 가중치는 α = 2 × sigmoid(z)로 정의하여 1에서 학습을 시작한다.

### 3. Intent-only Fusion 및 메커니즘 분석 (C0–C5)

Residual 전체를 조절하면 의도 정보뿐만 아니라 Backbone 표현도 함께 변경된다. Intent Guidance 자체의 효과를 구분하기 위해 가중치 α를 정규화 이전의 G에만 적용했다.

```text
C2–C5: H + Dropout(LayerNorm(α · G + last))
```

C0은 G를 0으로 설정하여 Backbone Residual만 유지하고, C1은 B2에서 Self-enrichment를 제거한 비교군이다. C2–C5는 Global, Length, Confidence, Length + Confidence Gate를 각각 적용했다. Confidence는 예측된 상위 5개 Intent logit의 sigmoid 평균을 detach하여 계산한다.

각 실험에서 동일 Seed의 Warm-up Backbone을 사용했다. 같은 체크포인트로 Guidance 제거 검증을 수행하여 학습 구조의 효과와 추론 시점 의도 활용 여부를 구분해 분석했다.

## 실행 방법

공식 구현의 [commit 44ea972](https://github.com/Gyu-Seok-Lee/SPRINT_SIGIR26/tree/44ea9720df0784ca3b1c2a901a2767835a57e039)을 기준으로 작성했다. 원본 모델 코드, 데이터셋, 임베딩 및 체크포인트는 저자의 공식 저장소에서 별도로 확보해야 한다.

### 환경 및 데이터 준비

```bash
git clone https://github.com/doithyun/SPRINT_Implementation.git
git clone https://github.com/Gyu-Seok-Lee/SPRINT_SIGIR26.git
cd SPRINT_SIGIR26
git checkout 44ea9720df0784ca3b1c2a901a2767835a57e039
cd ../SPRINT_Implementation
python reproduction/package_source.py ../SPRINT_SIGIR26
```

생성된 비공개 입력 파일 `reproduction_upload.zip`을 Google Drive의 `MyDrive/SPRINT_reproduction/`에 저장한다. Colab T4 GPU에서 노트북을 열고 Drive를 연결한다. Python 3.10 및 PyTorch 2.5.1 환경은 노트북에서 설정한다.

### 노트북 실행 순서

| 순서 | 노트북 | 실험 내용 |
| --- | --- | --- |
| 1 | [00_reproduction](notebooks/00_reproduction.ipynb) | SASRec·SPRINT 5개 Seed 실험 |
| 2 | [01_ablation_session_length](notebooks/01_ablation_session_length.ipynb) | A0–A6 및 세션 길이 분석 |
| 3 | [02_adaptive_fusion](notebooks/02_adaptive_fusion.ipynb) | B1–B4 Residual Gate 실험 |
| 4 | [03_intent_only_fusion](notebooks/03_intent_only_fusion.ipynb) | C0–C5 Intent-only Gate 및 활성화 진단 |

첫 번째 노트북에서 Seed 0 실행을 확인한 후 `RUN_FIVE_SEEDS = True`로 설정하여 실행하고 Run ID를 기록한다. 이후 각 노트북의 `PREVIOUS_RUN`에 해당 Run ID를 지정한다. 이전 체크포인트와 결과 폴더는 유지하며 순서대로 실행한다.

원래 Colab 실험에서 위 성능을 얻었으며, 공개용으로 정리한 노트북의 경로 설정 및 Runtime Adapter는 정적 검증을 거쳤지만 GPU에서 다시 실행하지 않았다. 후속 실험에서는 체크포인트와 데이터셋 해시를 검증한다.

## 저장소 구성

```text
├── notebooks/       재현 실험 및 후속 분석 노트북
├── reproduction/    원본 코드 패키징, 실행 및 검증 도구
└── results/         재현 Seed별 결과와 추가 실험 집계
```

후속 실험의 Seed별 원시 순위와 모델 체크포인트는 포함하지 않았다. 5개 Seed의 집계 성능은 동일 Test Set에서 관측된 서술적 비교이며, 통계적 유의성이나 다른 데이터셋에서의 일반화는 별도로 검증해야 한다.

## 참고 논문

- Lee et al. (2026). [SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation](https://doi.org/10.1145/3805712.3809756). SIGIR 2026.
- [저자 공식 GitHub 저장소](https://github.com/Gyu-Seok-Lee/SPRINT_SIGIR26)

본 저장소는 논문과 저자 원본 구현을 바탕으로 재현 및 후속 실험을 수행한 독립적인 연구 프로젝트다. 원 논문의 모델 구조와 데이터에 대한 출처는 원저자에게 있으며, 본 저장소는 실험 프로토콜과 추가 분석 및 결합 방식 확장을 중심으로 구성했다.

```bibtex
@inproceedings{lee2026sprint,
  author = {Lee, Gyuseok and Kweon, Wonbin and Yue, Zhenrui and Liu, Yaokun
            and Liu, Yifan and Yoon, Susik and Wang, Dong and Kang, SeongKu},
  title = {SPRINT: Scalable and Predictive Intent Refinement for LLM-Enhanced Session-based Recommendation},
  booktitle = {Proceedings of the 49th International ACM SIGIR Conference on
               Research and Development in Information Retrieval},
  year = {2026},
  pages = {902--912},
  doi = {10.1145/3805712.3809756}
}
```
