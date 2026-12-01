# 추가 대역을 분리한 250 Hz 대조 결과

2026-12-01. **같은 250 Hz 배열·encoder에서 원500 Hz의 추가 대역을 보존한 이득은 확인되지 않았다.** High−low AUROC −.000131 [−.000460,+.000146]이다. 두 경로 자체가 원100 Hz 모델보다 높은 점수를 보인 사실은 보존하되, 이를 고주파 정보의 이득으로 해석하지 않는다.

## Primary 대조

[사전 설계](README.md): 같은 원500 Hz에서 low는500→100→250, high는500→250. SciPy polyphase 변환, 동일0.8초×250 Hz/12유도, 235,685 parameters, 동일 QRS/token mask/timing과 원100 Hz train-only RMS. Train1–7/validation8/seed42, JS1·BCE 선택·float32/TF32 off다.

| 입력 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best / 종료 | 학습 초 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Low/control | .945545 | .862701 | .835335 | .942336 | 18 / 23 | 226.3 |
| High | .945414 | .862339 | .835310 | .942440 | 18 / 23 | 227.9 |

High−low ΔAP −.000362 [−.001122,+.000357], 최악 offset ΔAUROC +.000104 [−.000436,+.000427]. Matched-zero→worst 하락폭 차이는 −.000248 [−.000503,+.000183]다. 500회 환자 paired bootstrap이며 seed/반복 development 선택의 불확실성은 포함하지 않는다.

Class별 AUROC 변화는 CD−.000456/HYP+.000377/MI−.000359/NORM−.000179/STTC−.000039이며 모든 구간이0을 포함했다. STTC 비동반 HYP도 .911154→.911110이다. High가 병적 미세 파형을 잘 읽었다거나 저주파 입력과 통계적으로 동등하다고 결론 내리지 않는다.

## 원100 Hz와의 관계

기존 원100 Hz/215,461parameter control의 .943000보다 두250 Hz 조건의 점수가 높다. 하지만 **소스 필터·표본 격자·convolution kernel/stride·parameter 수·초기화 경로**가 함께 달라 직접적인 matched 비교가 아니다. 추가 대역은 방금 대조에서 원인이 확인되지 않았으므로, 향후 이 신호를 확인한다면 먼저 같은100 Hz 모델에서 제공100 Hz와 원500→100 Hz의 전처리 경로를 분리하는 것이 낫다. 기존 최고점을 새 기준으로 자동 승격하지 않는다.

이번 결과로 250/500 Hz의 모든 방법이 무효라고 일반화하지 않는다. 추가 대역 자체의 filter/Hz grid는 중단하고, 사전 고정한 독립 head/표현 규제 대조를 먼저 수행한다. 입력 경로의 원인 분리는 후속 후보로 남긴다.

## 검증과 자료

Bundle `checkpoints/active/input_resolution/20261201T055010Z`, source `b546d7b`, exit0, 38파일SHA검증. CPU 재추론 최대 확률 오차 **8.39e-7**. Fold8 전체2,129 ECG/1,854명, same-token offset−40/−20/0/+20/+40 ms. Fold9/10 미사용.

공식 원500 Hz folds1–8만 다운로드하여 개별 파일SHA를 검증했다. 두 약2.05GB 캐시의 manifest와 전체배열SHA가 로컬과 동일한 것을 확인한 뒤 사용했다. 원자료 전송/캐시 비용은 위 순수 학습시간에 포함하지 않았다.

[비교](tables/comparison.csv), [paired 구간](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [robustness](tables/robustness_paired_deltas.csv), [재현](tables/replay.json).

![Crop robustness와 학습 곡선](tables/training_audit.png)
