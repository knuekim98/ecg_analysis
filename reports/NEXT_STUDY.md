# 다음 우선순위: 선택 지표의 전이 여부

2026-12-01 사전 계획. **아직 구현·학습하지 않은 다음 세션의 실험**이다. 현재 residual/encoder 변경의 clean 이득은 작고, EMA의 이득은 더 반복됐다. 같은 작은 모델에서 checkpoint 선택 기준과 최종 ranking 지표의 불일치를 먼저 확인한다. 새 kernel/width/EMA decay grid는 진행하지 않는다.

## 질문과 분할

**같은 학습 경로에서 EMA checkpoint를 AUROC로 선택하면 BCE로 선택할 때보다 다른 development fold의 AUROC가 좋아지는가?** AP 선택은 보조 비교다. [2026 비교 논문](https://arxiv.org/html/2609.12803v1)도 AP 기반 선택을 사용하지만 이것이 우리 데이터에서의 이득을 보장하지는 않는다.

- Train: 공식 folds1–6. Train RMS는 이 환자들만으로 새로 적합한다.
- Checkpoint selection / stopping: fold7만 사용한다.
- 내부 비교: 모든 학습·선택이 끝난 뒤 고정된 checkpoint를 fold8에서 평가한다. Fold8을 epoch별로 보거나 종료 기준에 쓰지 않는다.
- Folds9/10은 사용하지 않는다. Fold8은 지금까지 반복 개발에 사용했으므로 독립 최종 test로 이름 붙이지 않는다.

현재 folds1–7/8보다 학습 데이터가 적어지는 것은 모든 선택 조건에 공통이다. 기존 절대 점수와 새 점수를 직접 우열 비교하지 않는다. 선택 자료와 평가 자료를 분리하는 이유는 같은 validation 지표를 최적화한 값 자체로 방법의 개선을 판단하지 않기 위해서다. 이는 [모델 선택 과적합에 대한 연구](https://www.jmlr.org/papers/v11/cawley10a.html)의 일반적 문제를 이 실험에 적용한 설계다.

## 고정할 조건

원0.8초 beat class-attention + two-view JS1, linear head, EMA .99/기존 BN 정책을 사용한다. 새 temporal block이나 post-pooling residual은 넣지 않는다. AdamW3e-4/wd.01/batch128, 최대40 epoch, online fold7 BCE patience5를 공유한다. Float32/AMP off/cuDNN·matmul TF32 off를 명시하고 control도 새로 학습한다.

한 학습 경로에서 fold7의 **EMA 최소 BCE / 최대 macro-AUROC / 최대 macro-AP** checkpoint 세 개를 저장한다. 동점은 이른 epoch를 선택한다. Online 최소 BCE는 참고용으로 함께 저장할 수 있으나 primary는 EMA AUROC 선택−EMA BCE 선택이다. 종료 예산은 동일 online BCE 경로이므로 “selection만 변경한 효과”와 “더 오래 학습한 효과”를 섞지 않는다. 새 조건마다 별도 학습할 필요가 없다.

모든 train/selection/evaluation 환자 집합의 교집합이 비어 있는지, normalization fit IDs, QRS/cache/precision, 같은 online trajectory와 EMA update 수를 검사한다. 선택 epoch가 실제 fold7 지표의 정해진 극값과 일치하는지 자동 검증한다. Fold8 예측은 세 checkpoint가 모두 고정된 뒤 생성한다.

## 판단과 이후 순서

1. Seed42 한 경로에서 primary fold8 macro-AUROC 차이를 보고한다. Macro-AP, 각 superclass, BCE/Fmax, matched crop robustness와 비용을 함께 기록한다. AP selector가 좋아도 primary를 사후 교체하지 않는다.
2. 환자 대응 bootstrap과 point estimate를 보되 CI의0 포함을 곧바로 동등성으로 해석하지 않는다. 다른 지표/클래스 손실과 함께 근거별 후보 분류를 적용한다.
3. 유망하면 같은 조건 seeds43/44로 확인한다. 차이가 거의 없으면 선택 기준 grid를 늘리지 않고 기존 BCE 정책을 유지한다.
4. 그다음 새 정보 가설은 원500 Hz 파형의 추가 대역이다. 먼저 train/development에서 원100 Hz와의 대응·전압·위상·고주파 에너지를 감사한 뒤, 같은 입력 크기/모델의 band-limited control 대 실제 고해상도 입력을 설계한다. 단순100 Hz 보간을 새 정보라고 부르지 않는다. 새 cache·전송 비용 때문에 이번2시간 세션에서는 수행하지 않았다.

Temporal residual, GELU head, EMA와 고정3-crop은 [근거별 후보](CANDIDATES.md)에서 보존한다. 새 설정을 조합할 때는 각 요소의 단독 이득 합계가 조합 이득일 것이라고 가정하지 않는다. 최종 소수 recipe의 재현과 공식 split 평가를 위해 남은 탐색 예산을 배분한다.
