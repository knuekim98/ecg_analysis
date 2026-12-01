# 같은100 Hz 정보의 표본 격자 결과

2026-12-01. **추가 고주파 원정보 없이도 250 Hz 입력 경로의 작은 성능 신호가 남았다.** AUROC +.001592 [−.000642,.004077]은 불확실하고 AP +.005949 [.000603,.010880]는 양의 환자 구간이다. 단일seed 결과이므로 채택이나 순수 표본격자 효과로 단정하지 않는다.

| 조건 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best / 종료 | 학습 초 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| 원100 Hz | .943000 | .854637 | .827761 | .939758 | 18 / 23 | 153.4 |
| 같은기록100→250 Hz | .944593 | .860586 | .836298 | .942152 | 19 / 24 | 512.8 |

Primary는 보간−원100 Hz다. 같은 .8초/JS1/RMS/QRS/환자/데이터 순서에서 비교했다. **필터 kernel/stride와 parameter 수215,461→235,685도 함께 변경**됐으므로 정보량·sampling rate·용량 각각의 인과효과는 아니다. 원100 Hz의 학습 이력과 전체 tensor가 기존 control과 정확히 같고 예측CSV도 byte 단위로 일치했다.

최악 offset +.002394 [−.000405,.004656], nonzero offset 평균 +.001704 [−.000576,.004117], zero→worst 하락폭 차이 −.000864 [−.001968,.000686]. 모두 불확실하므로 위치 민감도를 해결했다고 쓰지 않는다. Fmax는 validation-tuned sample-centric 값이다.

Class AUROC 차이는 CD+.002912/HYP−.001151/MI+.005393/NORM−.000460/STTC+.001267. MI만 탐색적 미보정 환자 구간 [.000078,.011861]이 양수다. AP는 CD/HYP/MI/STTC가 높고 NORM은 낮았다. STTC 비동반 HYP는 .910506→.906674로 낮아 **HYP 병목이 해소된 것은 아니다.**

## 비용과 다음 판단

원100 대비 **3.34배 순수 학습시간**이며 약1epoch 차이만으로 설명되지 않는다. 기록 전체를 매번 polyphase 보간하는 CPU 입력 경로와250 Hz encoder가 함께 포함된 시간이다. 기존250 Hz 캐시 실험과 실행경로가 달라 순수 GPU 연산 증가로 해석하지 않는다. 향후 캐시 최적화는 동일 수치 입력을 먼저 확인해야 한다.

작은 양의 신호로 보존한다. [추가 대역](../input_resolution/RESULTS.md)의 이득 부재, [고정 weight source 교체](../../reference/input_source/RESULTS.md)의 작은 변화와 합치면, 다음 질문은 정보 대역보다 **표현 경로와 용량**이다. [용량 대조 계획](CAPACITY_PLAN.md)에서 원100 Hz의 receptive field를 유지한 channel 폭만 바꿔 약같은 parameter 예산을 시험한다. 이는 새로운 matched 대조이며 현재보간 결과의 확정 재현을 대신하지 않는다. 비율·Hz grid, 기존 residual/EMA/3-crop 조합, 새fold 평가는 보류한다.

Bundle `checkpoints/active/sampling_grid/20261201T072524Z`, source `815c895`, exit0,38파일SHA 검증. 전체2,129 ECG/1,854명 CPU 재추론 최대오차 control6.00e-7/interpolated1.20e-6 미만. Train1–7/development8/seed42, paired patient bootstrap500. Seed/반복development 선택의 불확실성은 이 구간에 포함되지 않는다. Fold9/10 미사용.

[비교](tables/comparison.csv), [paired](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [robustness](tables/robustness_paired_deltas.csv), [기존control 일치](tables/anchor.json), [CPU재현](tables/replay.json).

![학습과 crop robustness](tables/audit.png)
