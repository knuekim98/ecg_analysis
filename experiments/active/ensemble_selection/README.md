# 최종 recipe와 ensemble 선정

2026-12-01 사용자 승인: folds1–9를 개발에 사용하고 최종 후보를 확정한다. Factorial 조합은 하지 않는다. Test10은 학습·가중치·threshold·선택·평가에 사용하지 않는다. 직전의250 Hz×EMA 조합 계획은 이번 범위에서 제외하고 **이미 확정한 단독 모델의 결합**을 평가한다.

## 순서와 완료 조건

1. 검증된fold8 단독 예측에서 동일 구조 seed 평균, 이질적 평균, 확률/로그오즈 평균, 제한된 가중치와 class별 regularized stacking을 비교한다. 예비 네 모델도 저비용의 예측 분석에 포함한다. 이미 base checkpoint 선택에 사용한fold8이므로 여기의 meta cross-validation도 독립 검증으로 부르지 않는다.
2. EMA/BiGRU와 최대2개 추가 계열로 좁힌다. 추가 계열은3-seed 평균 예측의 EMA와1:1 확률 평균에서 EMA3-seed 대비 AUROC .0005 이상 및 AP 비음수인 것을 우선하고, 같은 조건에서 상위 AUROC 순으로 선택한다. 탈락은 모든 ensemble 가중치에서 무효라는 뜻이 아니다. 실제 결과와 선택 이유를 기록한다.
3. Folds1–8에서 patient-disjoint **8-fold OOF** 예측을 만든다. 각holdout fold를 뺀7개fold로 학습하며 holdout label을 epoch/정규화에 사용하지 않는다. 학습epoch은 이전 독립 실험의 best-epoch 중앙값으로 사전 고정한다. 한 seed42의 각계열 OOF 모델을 만들고, 가중치학습·단순평균·regularized stacking의 비교와 가중치 안정성을 OOF에서 평가한다. 모델/방법 선택은fold9를 보기 전에 고정한다.
4. Train1–8의 고정epoch 모델을seeds42/43/44로 학습하고fold9에서 후보 결합을 확인한다. Fold9는 checkpoint 선택에도 쓰지 않는다. 실패 시 사전 지정 단순한 대안으로 축소할 수 있으나 새param grid를 열지 않는다. 보고할 fold9 성능과 이후 최종학습본을 구분한다.
5. 최종 구성/epoch/결합/threshold 규칙을 고정한 뒤 folds1–9에서 최종 모델을 학습한다. 필요하면fold9의OOF 예측도 추가하여1–9 OOF로 동일 결합 알고리즘을 재적합한다. 새weights에 fold9 성적을 붙이지 않는다. 코드·실제weights·SHA·추론 재현·분석 보고서와Git push까지 완료한다.

첫 탐색에서 고정한 계열은 EMA/BiGRU/250 Hz/detrend다. 이전3-seed best epoch의 중앙값을 실제 저장기록에서 계산해 **EMA23, BiGRU9, grid19, detrend19**로 고정했다. 원A 참고는18epoch online weights다. OOF는계열별8fit(총32), train1–8 확인용은계열별3seed(총12), 합계44개궤적이다. EMA궤적에서원A18epoch를함께저장하므로별도fit으로세지않는다. Holdout 추론은예측만저장하고fold9 점수는결합방식고정전열지않는다.

OOF는seed42의단독각계열예측으로meta-model을학습한다. 확인/최종의3-seed에서는같은meta-model을 **각seed의계열조합에먼저적용하고마지막에seed평균**한다. 먼저seed평균해더매끄러워진입력에single-seed OOF stacker를적용하는분포차이를피한다. 학습epoch은고정되며새loop에는holdout loss/early stopping이없으므로과거best-checkpoint학습과동일weights를보장하지않는다. 모든주비교는이번동일loop의예측을사용한다.

OOF의각 base 학습은 평가환자를 제외하지만 이전fold8 연구로recipe가선택되었다는 간접 영향은 남는다. Meta-validation의학습OOF row들이다른 base training fold에서 생성된 의존성도 있으므로 OOF 점수는 선택을 위한개발지표다. 분리된fold9를 추가 확인으로사용하며, 과거fold9 연구이력을 고려해완전한 blind cohort라고표현하지 않는다. Stacking은학습자료의 in-sample 예측에 적합하지 않는다([scikit-learn 공식설명](https://scikit-learn.org/stable/modules/ensemble.html#stacked-generalization)).

공식 PTB-XL의권장8/1/1 split과 all1–9최종학습은 다른조건이다([데이터설명](https://physionet.org/content/ptb-xl/1.0.3/)). 비교용train1–8weights와실용최종1–9weights를모두보존한다. 두경로를섞어문헌우위나독립test성능을주장하지않는다.

## 고정 평가와 결합 메뉴

Primary macro-AUROC, 보조macro-AP·5-class AUROC/AP·BCE/Brier·고정threshold F1·sample-centric Fmax·비용·공통 합성잡음. 원A/EMA단독 및같은구조다중seed를기준으로한다. 평균 class AUROC −.003이상 반복손실은불리한tradeoff로판정한다. 작은차이에유의성만을요구하지않되복잡한모델은효과크기와안정성을함께입증해야한다.

결합 메뉴는 확률 동일가중, logit 동일가중, 전체 class 공유 nonnegative simplex BCE 최적화, class별 simplex(공유 가중으로 shrink), class별 logit logistic stacking(L2), 모든 class 예측을 함께 사용하는 linear stacking이다. 마지막 방식은 실제 label을 입력하지 않고4계열×5class의20개 예측 logit으로 label 간 예측 상관을 활용하는지를 본다. Global/class convex ridge=.01, 두 stacking의 C=.1을 먼저 고정한다. 민감도는 ridge .001/.1 및 C .01/1의 작은 범위를 OOF 내에서만 확인하며 fold9에서 선택하지 않는다. 음수 계수를 허용하는 stacking은 특히 class·오염·weight 안정성을 점검한다. Soft/hard gating, 고차 meta-network, 모든 부분집합 factorial은 추가하지 않는다.

OOF primary는8개 원fold의 macro-AUROC 평균이며 pooled OOF도 별도로 보고한다. 예측 순위가 서로 다른 학습모델 간에 비교되는 pooled값과 혼동하지 않는다. 메뉴는 전체4계열의6결합법, EMA와 각계열의3개 쌍,4개의 leave-one-family-out 동일가중,4계열 각각의 단독 참고다.8개 민감도 조건을 포함해 총25개이며 민감도는 안정성 확인용으로만 두고 사후 최고param을 승격하지 않는다. Meta5-fold는 환자별로 분리하고 정규화/결합fit/threshold는 각 meta-train에서만 수행한다.

추가 세 단독 참고(grid/BiGRU/detrend)는 OOF와fold9 점수를 열기 전에 목록에 포함했다. 예비 fold8의 grid3-seed가 EMA3-seed보다 높았으므로 앙상블을 EMA만과 비교해 불필요한 복잡성을 택하지 않기 위해서다. 추가 학습은 없고, 이 단독 모델에도 동일한 OOF 적격 조건과 간결성 선택 규칙을 적용한다. EMA는 그대로 기준 모델이며 확인 단계의 마지막 fallback이다.

OOF에서EMA 대비평균fold AP −.001 또는평균class AUROC −.003보다낮은모델은부적격이다. 적격후보중최고평균fold AUROC와차이.0005 이내이고AP차이.002 이내인것에서계열수가적고결합법이단순한것을기본recipe로고른다(동일비용에서는AUROC). 별도로최고점recipe도확인용으로고정한다. Fold9에서는기본→최고점→EMA 순서로, EMA3-seed평균대비AUROC비음수/AP손실≤.001/각classAUROC손실≤.003을만족하는첫후보를최종선정한다. 새가중치·threshold·계열grid를fold9에맞춰조정하지않는다. 이최종선택도validation사용이므로fold9를선택과완전히독립인test라고표현하지않는다.

Fold9에서는 예비 분석과 같은2-forward 비교도 기술 통계로 반복한다. EMA42+EMA43, EMA43+EMA44, EMA44+EMA42와 각seed의 EMA+다른 계열을 비교하고, 세 쌍의 평균 지표 차이에 환자 bootstrap을 적용한다. 쌍들이 모델을 공유한다는 점과 forward 수가 같아도 연산 시간이 다르다는 점을 명시한다. 이 분석은 구조 다양성과 seed 평균의 이득을 구분하기 위한 것이며 위 선택 규칙이나 가중치를 바꾸지 않는다.

모든환자·ECG·class정렬/OOF학습제외/전처리fit범위를검증하고표준화와meta-fit은각학습partition에만적합한다. 원모델코드는재사용하고기존실험의split guard를완화하지않는다. 새실험은자체split builder로1–9만명시적으로허용한다. Tqdm은cache/RMS·epoch/batch·추론·bootstrap에사용한다.

## 최종 bundle 추론

OOF에서 비교하는 모델은 다음 네 계열이다. 모든 모델은 같은 공식100 Hz 신호를 사용하며, grid의250 Hz는 추가 측정 정보가 아닌 보간이다. Grid는 커널과 stride도 함께 달라지므로 순수 해상도 효과라고 해석하지 않는다.

| 계열 | 입력과 구조 | Parameter 수 | 고정 epoch |
| --- | --- | ---: | ---: |
| EMA | 0.8초 beat CNN → class-attention →5 outputs, 학습 중 EMA.99 | 215,461 | 23 |
| grid | 100→250 Hz 보간 후 beat CNN, 앞쪽 커널/stride 조정 → class-attention | 235,685 | 19 |
| detrend | 기록별 선형 추세 제거 후 기존 beat CNN → class-attention | 215,461 | 19 |
| BiGRU | 전체10초 CNN → 양방향 GRU → 시간축 mean/max → MLP | 162,373 | 9 |

원 A 참고는 EMA와 같은 궤적의18epoch online weights다. EMA는 추론 시 추가 네트워크가 아니며 저장된 평균 가중치를 사용한다. Beat 세 계열은 학습 시 두 crop의 BCE 평균+JS1, BiGRU는 BCE를 사용한다. 학습률은 beat.0003/BiGRU.001, weight decay.01, batch128이며 mixed precision과 TF32는 끈다.

```mermaid
flowchart LR
    X["12-lead ECG: 100 Hz, mV"] --> P["계열별 고정 전처리"]
    Q["500 Hz 좌표의 QRS"] --> P
    P --> B["선택된 계열들: seed 42"]
    P --> C["선택된 계열들: seed 43"]
    P --> D["선택된 계열들: seed 44"]
    B --> E["고정 combiner"]
    C --> F["동일 combiner"]
    D --> G["동일 combiner"]
    E --> H["3-seed 확률 평균"]
    F --> H
    G --> H
    H --> I["CD / HYP / MI / NORM / STTC"]
```

BiGRU 경로는 QRS를 사용하지 않는다. 위 그림의 계열 목록은 OOF 선택과fold9 확인 후 좁혀진다.

최종 학습이 끝나면 `ensemble.json`, `final_recipe.json`, 각 계열/seed의 `.pt`, CPU/GPU 대조용 `inference_fixture.npz`를 하나의 bundle로 보존한다. 가중치와 원본 ECG는 Git에 넣지 않고 기존 checkpoint 전송 경로로 회수한다. 모델 선택/가중치/threshold는 JSON에 고정하고 코드와 보고서는 Git으로 관리한다.

프로젝트 루트에서 Python으로 다음처럼 사용한다. `BUNDLE`은 최종 회수 폴더이며 실제 경로와 검증 결과는 최종 보고서에 기록한다.

```python
from ecg.baseline.cache_utils import LEADS
from experiments.active.ensemble_selection.inference import EnsemblePredictor

model = EnsemblePredictor(BUNDLE, device="cpu")  # CUDA도 같은 API
result = model.predict(signals, qrs500, leads=LEADS, units="mV", sampling_rate=100)
probabilities = result["probabilities"]       # [N,5], classes에 명시된 순서
predicted_labels = result["predicted_labels"] # 고정 OOF threshold
```

`signals`는 유도 순서가 `LEADS`와 같은 `[N,12,1000]`의 물리 단위 mV 신호다. Record별 z-score를 적용하지 않는다. `qrs500`은 기존의 고정 QRS 검출 절차로 얻은 **500 Hz 좌표**의 R-peak 목록이며, 100 Hz 좌표를 그대로 전달하면 안 된다. 이 API는 QRS 검출을 대신 실행하지 않는다. 기존 packed cache와 QRS cache를 사용하면 학습과 같은 입력을 만들 수 있다. 모델 내부에서 train-only RMS, 필요한 detrend/interpolation, beat token 분할을 동일하게 적용한다.

각 seed 내에서 계열을 결합한 뒤 세 seed의 확률을 평균한다. `recipe="ema_reference"` 또는 `"base_reference"`로 참고 모델을 사용할 수 있다. 메모리 사용량은 호출 batch 크기로 조절한다. Latency는 QRS 검출과 모델 로딩을 제외하고 전처리·forward·결합을 포함한다. Fixture는 훈련 ECG를 이용한 직렬화/추론 대조이며 성능평가 자료가 아니다.
