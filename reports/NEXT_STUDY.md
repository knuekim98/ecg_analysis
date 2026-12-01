# 다음 우선순위: 독립 입력·학습 목적 탐색

진행 갱신: [SAM 결과](../experiments/active/sharpness/RESULTS.md)는 작은 성능 신호·비용상 후순위로 보존했다. [25/50/100% 환자수 대조](../experiments/active/data_scaling/README.md)를 실행 중이며 다음 GPU 대조는 준비 완료 순서에 따라 추가대역 또는 [주석 확신도 가중](../experiments/active/annotation_weighting/README.md)이다. 후자는 [주석 감사](../experiments/reference/annotation_audit/RESULTS.md)에서 얻은 가설이며, 단순한class별기여변화와구분하는3조건을고정했다. 어떤후보도다음대조에자동누적하지않는다.

2026-12-01 진행 갱신. [선택 기준3-seed](../experiments/active/checkpoint_selection/REPRO_RESULTS.md)는 작은 일관적 후보, [잡음 증강](../experiments/active/signal_noise/RESULTS.md)은 단일seed의 작은 양의 후보로 보존한다. [ASL](../experiments/active/asymmetric_loss/RESULTS.md)·[VICReg 초기화](../experiments/active/latent_pretraining/RESULTS.md)는 현재recipe에서 손실이 확인돼 grid를 중단했다. 다음은 [SAM 단독 대조](../experiments/active/sharpness/README.md)다. [추가 대역](../experiments/active/input_resolution/README.md)은 공식원본을 서버에서 직접 받아 로컬과 byte-identical한 캐시를 재생성 중이다. 이후에는 학습데이터양 곡선 등 아직 점검하지 않은 방향을 우선한다. 아래는 선택 기준의 과거 사전 계획이며 결과와 판단은 실험별 문서를 따른다. Residual/EMA/3-crop 등 추가 조합은 보류한다.

## 질문과 분할

**같은 학습 경로에서 online checkpoint를 AUROC로 선택하면 BCE로 선택할 때보다 다른 development fold의 AUROC가 좋아지는가?** AP 선택은 보조 비교다. [2026 비교 논문](https://arxiv.org/html/2609.12803v1)도 AP 기반 선택을 사용하지만 이것이 우리 데이터에서의 이득을 보장하지는 않는다.

- Train: 공식 folds1–6. Train RMS는 이 환자들만으로 새로 적합한다.
- Checkpoint selection / stopping: fold7만 사용한다.
- 내부 비교: 모든 학습·선택이 끝난 뒤 고정된 checkpoint를 fold8에서 평가한다. Fold8을 epoch별로 보거나 종료 기준에 쓰지 않는다.
- Folds9/10은 사용하지 않는다. Fold8은 지금까지 반복 개발에 사용했으므로 독립 최종 test로 이름 붙이지 않는다.

현재 folds1–7/8보다 학습 데이터가 적어지는 것은 모든 선택 조건에 공통이다. 기존 절대 점수와 새 점수를 직접 우열 비교하지 않는다. 선택 자료와 평가 자료를 분리하는 이유는 같은 validation 지표를 최적화한 값 자체로 방법의 개선을 판단하지 않기 위해서다. 이는 [모델 선택 과적합에 대한 연구](https://www.jmlr.org/papers/v11/cawley10a.html)의 일반적 문제를 이 실험에 적용한 설계다.

## 고정할 조건

원0.8초 beat class-attention + two-view JS1, linear head를 공통 기준으로 유지한다. EMA, 추가 residual block/head, 3-crop 평균을 적용하지 않는다. AdamW3e-4/wd.01/batch128, 최대40 epoch, fold7 BCE patience5를 공유한다. Float32/AMP off/cuDNN·matmul TF32 off를 명시하고 control도 새로 학습한다. 원래 위치 평가는 single crop이며, 별도 이동 스트레스 평가의 예측들도 평균하지 않는다.

한 학습 경로에서 fold7의 **online 최소 BCE / 최대 macro-AUROC / 최대 macro-AP** checkpoint 세 개를 저장한다. 동점은 이른 epoch를 선택한다. Primary는 AUROC 선택−BCE 선택이다. 종료 예산은 동일 BCE 경로이므로 “selection만 변경한 효과”와 “더 오래 학습한 효과”를 섞지 않는다. 새 조건마다 별도 학습할 필요가 없다.

모든 train/selection/evaluation 환자 집합의 교집합이 비어 있는지, normalization fit IDs, QRS/cache/precision, 동일한 학습 경로와 종료 예산을 검사한다. 선택 epoch가 실제 fold7 지표의 정해진 극값과 일치하는지 자동 검증한다. Fold8 예측은 세 checkpoint가 모두 고정된 뒤 생성한다.

## 판단과 이후 순서

1. Seed42 한 경로에서 primary fold8 macro-AUROC 차이를 보고한다. Macro-AP, 각 superclass, BCE/Fmax, matched crop robustness와 비용을 함께 기록한다. AP selector가 좋아도 primary를 사후 교체하지 않는다.
2. 환자 대응 bootstrap과 point estimate를 보되 CI의0 포함을 곧바로 동등성으로 해석하지 않는다. 다른 지표/클래스 손실과 함께 근거별 후보 분류를 적용한다.
3. 유망하면 같은 조건 seeds43/44로 확인한다. 차이가 거의 없으면 선택 기준 grid를 늘리지 않고 기존 BCE 정책을 유지한다.
4. 그다음 새 정보 가설은 원500 Hz 파형의 추가 대역이다. 먼저 train/development에서 원100 Hz와의 대응·전압·위상·고주파 에너지를 감사한 뒤, 같은 입력 크기/모델의 band-limited control 대 실제 고해상도 입력을 설계한다. 단순100 Hz 보간을 새 정보라고 부르지 않는다. 새 cache·전송 비용 때문에 이번2시간 세션에서는 수행하지 않았다.

그 이후의 독립 탐색 후보는 기존 [연구 구상](RESEARCH_PLAN.md)의 신호 증강, 다른 학습 목적/규제, latent 표현 학습·prototype, 학습 데이터 양 곡선이다. 먼저 수행한 실험과 중복되는지 및 오류 근거가 있는지 확인하고, 결과에 따라 한 방향씩 선택한다. 이 목록을 모두 실행할 의무나 고정 순서로 해석하지 않는다.

Temporal residual, GELU head, EMA와 고정3-crop은 [근거별 후보](CANDIDATES.md)에서 보존만 한다. 주요 미탐색 방향을 검토하고, 서로 다른 오류를 줄이는 후보와 재현·비용 근거가 충분히 모였을 때 조합 단계로의 전환을 별도로 결정한다. 그 전에는 유망한 변경을 다음 실험의 기본 설정에 자동으로 누적하지 않는다.
