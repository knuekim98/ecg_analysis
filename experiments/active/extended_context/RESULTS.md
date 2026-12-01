# 확장 문맥: 현재 구현은 후순위

2026-12-01. 같은 크기의 padded 입력과 실제 1.2초 파형을 비교했을 때 **실제 문맥의 AUROC와 이동 강건성이 낮았다.** 원래 0.8초 JS를 유지한다. 이 결과는 모든 P/T 또는 긴 문맥 모델이 무효라는 뜻이 아니라, 현재 encoder와 학습법에서 바깥 200+200 ms를 넣는 방식의 손실이다.

## 결과

Train folds 1–7 / validation fold8, seed42. [사전 설계](README.md)의 세 조건 모두 best18/종료23 epoch였다. 기존 RMS·paired crop·JS·LR·선택 정책을 유지했다.

| 지표 | 원래 0.8초 anchor | 1.2초 padded control | 실제 1.2초 |
| --- | ---: | ---: | ---: |
| Macro-AUROC | .943004 | .943823 | .940814 |
| Macro-AP | .854634 | .855450 | .851654 |
| 비가중 validation BCE | .243282 | .240945 | .247151 |
| Sample-centric validation Fmax | .827761 | .829950 | .825357 |
| 최악 offset AUROC | .939755 | .940447 | .937988 |
| 파라미터 | 215,461 | 297,381 | 297,381 |
| 학습 시간(초) | 212.22 | 231.75 | 213.15 |

세 경로 총 657.13초, 약 11분이며 사후 평가·bootstrap·전송은 제외한다. Padded/real의 미세 시간 차이는 한 번의 실행 결과다. 같은 크기의 두 조건 초기 tensor는 모두 같고, anchor의 최종 weight/학습 이력/초기 hash는 이전 JS와 정확히 일치했다.

환자 단위 paired bootstrap500, 고정 seed/checkpoint에 조건부인 탐색적 95% 구간이다.

| 대조 | Δ AUROC [95% 구간] | Δ AP [95% 구간] | Δ 최악 offset AUROC [95% 구간] |
| --- | --- | --- | --- |
| **Real − padded (primary)** | −.003009 [−.004622, −.001045] | −.003796 [−.007828, +.000541] | −.002459 [−.004568, −.000665] |
| Real − anchor | −.002190 [−.003725, −.000476] | −.002980 [−.007162, +.001705] | −.001767 [−.003837, −.000188] |

모든 클래스의 real−padded AUROC 점차이가 음수였다. 특히 STTC −.004716 [−.008078,−.001360]이었다. Train BCE는 실제 파형 조건에서 더 낮아졌지만 validation BCE는 높아져, 더 쉬운 학습 적합이 일반화 개선으로 이어지지 않았다. 추가 문맥의 잡음·중복 또는 최적화 문제 중 무엇이 원인인지는 분리하지 못했다.

Padded−anchor AUROC는 +.000819이며 역방향 구간을 뒤집으면 [−.000496,+.002195]다. 작은 용량/경계처리 신호는 기록하지만 확정적 이득이 아니므로 padded 구조만을 새 기준으로 채택하지 않는다. Real의 matched-zero→worst 하락폭은 조금 작아도 전체 offset 곡선 자체가 낮아, 이를 robustness 개선이라 부르지 않는다.

![원래/이동 성능과 학습 곡선](../../../reports/figures/extended_context.png)

## 검증과 다음 단계

- Vast RTX3090, torch2.14.1+cu130, source `c639df4`, bundle `checkpoints/active/extended_context/20261201T014249Z/`. 다운로드 52개 파일 SHA-256 검증 완료.
- CPU 재추론 최대 확률 차이 1.31e-6 이하. 입력/paired mask/경계/난수/gradient 검사와 전체149개 검증을 통과한 뒤 실행했다. [Anchor·초기값 검증](tables/control_verification.json), [재추론](tables/replay.json), [원래 위치 차이](tables/paired_deltas.csv), [robustness 구간](tables/robustness_paired_deltas.csv), [전체 수치](tables/comparison.csv)를 보존한다.
- 현재 1.2초 real은 **손실 근거가 있는 구현**으로 분류하고 길이 grid·추가 seed에 예산을 바로 쓰지 않는다. Residual/EMA처럼 양의 신호가 있는 후보와 구분한다.
- 다음은 원래 0.8초에서 [residual × EMA .99](../residual_ema/README.md) 조합의 추가 가치와 상호작용이다. 이후 [고정 저역통과 대조](../anti_alias/README.md)로 남은 이동 민감도를 점검한다. Fold9/10은 사용하지 않았다.
