# 느린 기저선 증강 결과

2026-12-01. **작지만 여러 지표가 같은 방향인 단일seed 후보로 보존한다.** Sine−control AUROC +.001524 [−.000364,.003327], AP +.002329 [−.002239,.006427]로 아직 확정 우위는 아니다. 다섯class AUROC 점 변화가 모두 양수이며 고정기저선 오염에서도 이득 신호가 남았다. 기존 개선요소와 조합하지 않는다.

## Clean과 crop 평가

[설계](README.md): 원100 Hz/.8초/class-attention/JS1/215,461parameters. 같은 전체 초기weight, 같은 record phase/frequency 난수와 crop순서, clean validation BCE 선택. 두view는 같은기록의 변동을 공유하며 파생사지유도 관계를 유지했다. 진폭0 대조도 같은난수를 소비하므로 **이번 paired control**을 기준으로 한다.

| 조건 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best / 종료 | 학습 초 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| Control | .942687 | .855768 | .828078 | .940046 | 25 / 30 | 276.9 |
| Peak .02mV sine | .944211 | .858097 | .828612 | .941175 | 22 / 27 | 255.1 |

최악offset +.001129 [−.000641,.003304], nonzero offset 평균 +.001560 [−.000155,.003224]. Zero→worst 하락폭 차이는 **+.000373** [−.000846,.001299]로 더 작지 않았다. 따라서 위치민감도 개선으로 채택하지 않는다. 0.92배 학습시간은3epoch 빠른 종료를 포함하며 추론구조·비용은 같다. Validation BCE는 .243114→.243433으로 약간 높다. Fmax는 validation-tuned sample-centric 값이다.

Class AUROC 차이 CD+.000178/HYP+.003302/MI+.002722/NORM+.001265/STTC+.000152, 각 탐색적 환자구간은 모두0을 포함한다. AP는 HYP/MI/NORM에서 높고 CD−.001054/STTC−.000897에서 낮았다. STTC 비동반 HYP는 .906020→.908650. 모든class·모든metric이 개선된 것은 아니다.

## 미리 고정한 합성기저선 stress

같은 seed1701+ECG ID로 peak0/.02/.05mV 변동을 두 고정모델에 적용했다. 새학습/선택 없이 동일QRS·token·환자를 유지한다. Peak는 I/II/V1–V6 기준이며 전체12lead RMS가 아니다.

| Peak | Control AUROC / AP | Sine AUROC / AP | ΔAUROC [환자95%구간] |
| --- | --- | --- | --- |
| 0 | .942687 / .855768 | .944211 / .858097 | +.001524 [−.000364,.003327] |
| .02mV | .942810 / .855699 | .944229 / .858202 | +.001419 [−.000545,.003184] |
| .05mV | .941825 / .852566 | .943867 / .857114 | +.002041 [.000042,.003900] |

고정 .05에서 AP차이 +.004548 [.000022,.008739]도 양의 구간이다. Clean→최악level AUROC 하락은 control .000862/sine .000344이며 **하락폭 차이 −.000518 [−.001054,.0000023]**로 감소 방향이나 구간은0을 포함한다. 경계에 가까운 결과를 이유로 bootstrap 횟수나 level을 바꾸지 않았다. 고정 .05의 대조와 bootstrap마다 최악level을 다시 정하는 대조는 추정대상이 달라 구간도 다르다.

여러보조검정 미보정·단일seed·합성오염의 한계가 있다. 실제 artifact나 QRS 검출기의 robustness가 입증된 것은 아니다. 다만 Gaussian 실험과 달리 이 설정에서는 baseline 하락폭 감소 방향도 보여, **낮은추론비용의 재현 후보**로 보존한다.

## 판단과 검증

진폭/주파수 grid를 확장하지 않는다. [다음100 Hz 용량 대조](../encoder_capacity/README.md)는 준비된 독립 실험이며 기저선 증강을 기본으로 추가하지 않는다. 이후 후보를 압축할 때 이 고정recipe의 seeds43/44 재현을 Gaussian 미세튜닝보다 우선 검토한다. 작은양의 신호·미확정 우위·명백한 실패를 구별하며 이번결과만으로 모델을 승격하지 않는다.

Bundle `checkpoints/active/baseline_wander/20261201T073902Z`, source `67212fd`, exit0. 38파일SHA 확인, CPU 전체2,129 ECG/1,854명 예측 최대오차1.96e-6 미만. Train1–7/development8/seed42, 환자 paired bootstrap500. Fold9/10 미평가, 원cache/RMS/QRS 보존. Stress의 전체clean replay도 같은허용치로 통과했다. 저장된6개 stress예측에서 환자별 clean/오염 결과를 함께 resample한 추가하락폭 구간은 재학습 없이 계산했다.

[비교](tables/comparison.csv), [paired](tables/paired_deltas.csv), [class](tables/per_class.csv), [crop](tables/robustness_paired_deltas.csv), [CPU재현](tables/replay.json), [stress](tables/baseline_stress/comparison.csv), [stress paired](tables/baseline_stress/paired_deltas.csv), [하락폭](tables/baseline_stress/degradation_paired_deltas.csv).

![학습과 crop](tables/audit.png)

![고정기저선 오염](tables/baseline_stress/baseline_stress.png)
