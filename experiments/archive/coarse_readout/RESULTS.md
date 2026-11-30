# Coarse readout 결과: 기존 flatten encoder 유지

2026-11-30. 사용자 업로드 `checkpoints/archive/coarse_readout/`를 분석했다. 공식 fold 9 **2,146 ECG / 1,917명**, seed 42다. Fold 10은 평가하지 않았다.

| 지표 | Control: flatten | Coarse: 5-bin mean/max | Coarse−control |
| --- | ---: | ---: | ---: |
| 원래 위치 macro-AUROC | 0.932091 | 0.930763 | −0.001328 |
| Macro-AP | 0.826143 | 0.819172 | −0.006971 |
| Sample-centric Fmax | 0.812495 | 0.811077 | −0.001417 |
| 최악 이동 AUROC | 0.928899 | 0.927957 | −0.000943 |
| 비영점 네 이동 평균 AUROC | 0.929857 | 0.929575 | −0.000282 |
| Matched 0→최악 하락 | 0.003139 | 0.002749 | −0.000390 |
| HYP AUROC (STTC 비동반) | 0.877649 | 0.889170 | +0.011521 |
| 파라미터 | 215,461 | 133,541 | −81,920 |

Fmax는 validation에서 threshold를 탐색한 sample-centric 지표이며 micro-F1과 다르다. 원래 위치 평가는 전체 token, 이동 검사는 0/±20/±40 ms 모두에 남는 동일 **24,246 token**으로 계산했다. 모든 validation ECG는 유지했다.

## 불확실성과 클래스별 변화

동일 환자를 두 모델·모든 이동 조건에 함께 재표집한 bootstrap 500회 결과다.

| Coarse−control | 차이의 95% percentile 구간 |
| --- | ---: |
| 원래 위치 macro-AUROC | [−0.003237, +0.000581] |
| Macro-AP | **[−0.013300, −0.000553]** |
| 최악 이동 AUROC | [−0.002580, +0.001673] |
| 이동 평균 AUROC | [−0.001992, +0.001409] |
| 0→최악 하락폭 | [−0.002639, +0.000756] |

AUROC의 우열은 확정적이지 않지만, 원래 위치 지표가 전반적으로 낮고 AP 감소 구간은 0을 포함하지 않는다. 작은 이동 하락폭도 확실한 개선이 아니며, 출발점 AUROC가 낮아진 결과와 구분해야 한다. Coarse는 +20/+40 ms에서는 더 높았지만 −20/−40 ms에서는 낮았다. 전 방향의 강건성 우위로 해석하지 않는다.

| 클래스 | Control AUROC / AP | Coarse AUROC / AP |
| --- | ---: | ---: |
| CD | 0.933032 / 0.860094 | 0.929311 / 0.856697 |
| HYP | 0.908755 / 0.677784 | 0.913269 / 0.664618 |
| MI | 0.932460 / 0.844667 | 0.928022 / 0.828856 |
| NORM | 0.947985 / 0.934073 | 0.947226 / 0.932263 |
| STTC | 0.938221 / 0.814098 | 0.935984 / 0.813429 |

HYP AUROC +0.004514의 구간은 [−0.000526,+0.010144]이며 HYP AP는 오히려 낮아졌다. STTC 비동반 HYP 개선은 후속 오류 해석의 단서로 남기지만, 이를 근거로 HYP만 coarse로 교체하는 규칙을 만들지는 않는다. MI AUROC −0.004438의 구간은 **[−0.008508,−0.000423]**이고 AP도 낮다. 전체 5-superclass 성능 향상 목적에 맞춰 기존 flatten 구조를 유지한다.

두 모델 모두 best epoch 15 / 종료 20이다. 해당 validation BCE는 0.264814/0.268977, train BCE는 0.230653/0.233924다. Coarse의 파라미터 감소만으로 일반화가 개선되지는 않았다. 입력 표현 압축과 용량이 함께 바뀐 실험이므로 pooling 하나를 오류의 원인으로 확정할 수 없다.

T4 학습 시간은 377.8/378.8초였다. 파라미터는 줄었지만 이번 측정에서 학습 시간은 비슷했다. 최종 보고서·이동 평가·bootstrap 시간은 제외된 값이며 반복 속도 benchmark는 아니다.

## 결정: 초기 표현 학습으로 전환

LR, temporal-scale, coarse readout의 작은 변경으로 원래 위치 성능 향상이 확인되지 않았다. Two-view + JS의 강건성 이득은 보존하고, [기존 계획](../../../reports/RESEARCH_PLAN.md)의 **train-only masked reconstruction 사전학습**으로 넘어간다.

같은 원래 encoder/5-class attention 모델을 random initialization과 사전학습 initialization으로 비교한다. 외부 데이터·weight는 도입하지 않는다. 사전학습은 folds 1–8만으로 고정 20 epoch, 이후 동일한 supervised two-view + JS 조건으로 fine-tune한다. 사전학습 모델에만 추가 연산이 있으므로 동일 총 연산량 대조라고 주장하지 않는다. 구체적인 조건·Colab은 [PRETRAIN.md](../../active/masked_pretraining/README.md)에 고정했다. 작은 readout/bin/λ 탐색은 중단한다.

## 검증과 재현

```bash
python experiments/archive/coarse_readout/audit.py
```

분석 출력은 `outputs/archive/coarse_readout/`에 저장한다. 업로드된 checkpoint·예측 파일은 변경하지 않는다. 초기 공통 가중치, run/checkpoint metadata, QRS cache/해시, fold-9 ID·label·token 및 bootstrap 수치를 검증했다. 전체 validation을 CPU 재추론한 최대 확률 오차는 **control 5.35e-7 / coarse 6.57e-7**이었다.

이번 control은 직전 `consistency_beat-two-view-js`의 모든 학습된 가중치·buffer와 정확히 일치했다. 이는 같은 seed/설정의 재현 확인이며 독립 seed 검증은 아니다. 환자 bootstrap도 seed 변동과 반복된 fold-9 후보 선택 불확실성은 포함하지 않는다. 3-seed는 계속 보류한다. 모델 학습/optimizer update는 실행하지 않았다.
