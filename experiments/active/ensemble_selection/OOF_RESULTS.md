# Fold1–8 OOF 결합 방식 선정

2026-12-02. 이 결정은 **fold9 점수를 열기 전에** 고정했다. [OOF_DECISION.json](OOF_DECISION.json)의 순서대로 기본 후보 → 최고 OOF 후보 → EMA를 확인한다. [사전 설계](README.md)의 적격·간결성 기준과 고정 epoch는 변경하지 않았다.

## 선택

기본 후보는 **EMA / CNN–BiGRU / 100→250 Hz 경로의 동일가중 확률 평균**(`without_detrend`)이다. 최고 OOF 후보는 네 계열의 class별 convex 가중 평균(`all_convex_class`, ridge .01)이다. 확인 단계에서는 각 seed 내 계열 결합 후 seeds42/43/44의 확률을 평균한다.

| 구성 | 계열 수 | 평균 fold AUROC | 평균 fold AP | Pooled OOF AUROC | Pooled OOF AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| EMA | 1 | .939176 | .847346 | .938999 | .846305 |
| grid | 1 | .939266 | .846844 | .938250 | .844410 |
| EMA + grid | 2 | .941786 | .852952 | .941424 | .851853 |
| **EMA + BiGRU + grid, 동일가중** | **3** | **.942253** | **.854423** | **.941564** | **.852630** |
| 네 계열 동일가중 | 4 | .942257 | .854258 | .941627 | .852513 |
| 네 계열 global convex | 4 | .942486 | .854633 | .941963 | .853145 |
| 네 계열 class convex | 4 | .942576 | .854799 | .942083 | .853365 |
| 네 계열 class별 stacking | 4 | .942263 | .854341 | .941795 | .852892 |
| 네 계열 cross-class stacking | 4 | .941935 | .853544 | .941558 | .852348 |

Primary는 평균 fold AUROC다. 세 계열 평균은 최고점과 AUROC .000323 / AP .000376 차이로 사전 허용폭(.0005 / .002) 안에 있다. 두 계열이나 단독 모델은 최고점의 AUROC 허용폭 밖이므로 세 계열의 단순한 방식을 기본으로 고른다. [전체25개 결과](tables/oof_metrics.csv)에는 logit 평균, 나머지 leave-one-family-out, 단독과 민감도 조건도 보존했다. 민감도 조건은 최종 후보 선택에 사용하지 않았다.

## 상보성과 안정성

- 기본 후보−EMA는 평균 AUROC +.003077 / AP +.007077이며 두 지표 모두8/8 fold에서 양수다. AUROC 차이의 범위는 +.001887~+.004296이다. 최고 OOF 후보도 두 지표 모두8/8 양수다. [fold별 결과](tables/oof_by_fold.csv)
- 기본 후보의 평균 class AUROC 차이는 CD +.003454, HYP +.002386, MI +.003216, NORM +.002142, STTC +.004187이다. 평균 class 손실 guard를 통과했다.
- 네 계열 평균에서 각각 하나를 제외하면 AUROC 감소는 EMA .000568 / BiGRU .000736 / grid .001157 / detrend .000004다. Detrend를 제외한 세 계열의 단순 평균이 충분한 이유다. 계열 제거는 비용과 평균 가중치도 바꾸므로 순수한 인과 효과로 해석하지 않는다.
- BiGRU 단독은 .932459, detrend 단독은 .937310으로 적격 기준에 미달했다. BiGRU가 포함된 결합은 이득을 보였다. 단독 순위와 결합 기여를 구분하며 구조 차이만으로 상보성을 추정하지 않는다.
- Class convex의 meta5분할 평균 가중치는 EMA 약 .354–.374 / BiGRU .192–.206 / grid .327–.350 / detrend .094–.101이었다. 개별 class 가중치의 분할 간 최대 범위는 .0425다. Ridge .001/.01/.1의 AUROC는 .942561/.942576/.942373으로 작은 변동을 보였으며 기본 .01을 유지한다. [meta 상태](tables/oof_meta_states.json)
- Class별 stacking과 cross-class stacking은 class convex를 넘지 못했다. 이번 고정 메뉴에서 더 복잡한 결합을 채택할 근거는 부족하다.

## 재현과 해석 범위

17,084 ECG / 14,823 환자의 OOF1–8 예측이다. 각 계열은 seed42로 평가 fold를 제외한7개 fold에서 고정 epoch 학습했다. Meta5분할은 환자 단위이며 결합 적합·표준화·threshold는 meta-train에만 적합했다. 기본 후보의 meta-heldout threshold micro-F1은 .798173이고, 이는 최종 고정 threshold의 fold9 성능이 아니다.

OOF40개 checkpoint의 SHA, 학습/평가 ID, QRS cache, train-only RMS, class 순서, 초기화를 검사했다. 전체 OOF CPU 재추론의 GPU 예측 대비 최대 절대 확률 오차는 **3.90752e−6**으로 허용치2e−5를 통과했다. [감사 기록](tables/oof_audit.json). 원격44개 학습 궤적은 종료 코드0이고, 결과116개 파일은 원격 SHA와 일치했다. 이때 함께 생성한 fold9 예측은 아직 점수화하지 않았다.

학습 source는 `3b8796a0a9650f86053ae53a11d56a274dd76999`, OOF 분석 source는 `8c439b6caf0454505fdb2390d3b220403ede7553`다. 증거 bundle은 `checkpoints/active/ensemble_selection/20261201T150024Z`이며 가중치와 ECG 단위 예측은 Git 제외, 집계와 결정은 Git 보존이다.

이 OOF는 개발·선택 자료다. 이전fold8 recipe 탐색과 base 학습 간 의존성이 남아 있어 완전히 nested된 독립 CV로 부르지 않는다. 8개 fold의 양의 방향도8개의 독립 확증 실험을 의미하지 않는다. 다음 fold9는 고정된 후보의 추가 확인이며, 과거 연구 이력 및 이번 최종 선택 때문에 blind test로 표현하지 않는다. Fold10은 사용하지 않았다.
