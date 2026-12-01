# 외부 마지막 block 적응 결과

2026-12-01. **이번 설정에서는 적응 학습의 이득이 없었다.** Head-only와 마지막 block 조건 모두 3 epoch 연속 validation BCE를 개선하지 못해 사전 규칙에 따라 **초기 epoch0**이 선택됐다. 학습 후 나빠진 weight를 채택하지 않았으며, 외부 표현의 모든 fine-tuning 가능성이 없다는 결론은 아니다.

| 조건 | Trainable parameters | Best / 종료 | AUROC | Macro-AP | Fmax | 학습 초 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Head-only | 3,845 | 0 / 3 | .907878 | .774102 | .792998 | 6.1 |
| Block11 + norm + head | 7,093,253 | 0 / 3 | .907877 | .774102 | .792998 | 335.6 |

두 조건의 선택 BCE는 .30150908로 같았다. Last-block−head의 AUROC −5.21e-7/AP −3.07e-7은 cached feature와 온라인 encoder/head의 부동소수·동점 계산 차이 수준이다. **이 값을 학습 효과나 통계적 손실로 해석하지 않는다.** Fmax도 같고 두 조건의 selected state는 각자의 초기 상태다. Encoder 전체85,150,614개 중 마지막 block만 해제했으며 나머지 동결 state의 종료 hash 일치를 확인했다. 초기 encoder 학습 비용은 이번 시간에 포함되지 않는다.

## 판단과 한계

이 headLR1e-4/encoderLR1e-5/max10/patience3/고정 feature scaler recipe를 작은 계수·해제층 grid로 늘리지 않는다. [동결 probe](../external_pretraining/RESULTS.md)의 pretrained 대 random 이득은 보존한다. [전압·오류 분석](../external_pretraining/ERRORS.md)에서 드러난 HYP 약점과 global z-score의 전압 제거는 향후 입력 표현 연구의 근거지만, 현재 손실의 원인으로 입증된 것은 아니다. 원 A와 다른 입력/용량/사전학습 예산을 쓴 결과를 순수 사전학습 효과로 비교하지 않는다.

후속은 기존 계획의 [같은정보 표본 격자](../sampling_grid/README.md), [느린 기저선 증강](../baseline_wander/README.md)처럼 원A 위 독립 방향을 점검한다. 추가 조합이나 새 fold 평가는 하지 않는다.

Bundle `checkpoints/active/external_adaptation/20261201T071520Z`, source `a6838de`, exit0. 15파일 SHA 검증. Train1–7/development8/seed42, validation 2,129 ECG/1,854명. 저장된 전체 validation feature의 CPU head replay 최대오차 head3.22e-6/last-block8.08e-7 미만. **Encoder 전체 CPU replay는 arm당 처음4기록**이며 전체 head replay와 구분한다. 체크포인트는 변경 부분만 저장해 [고정 공식 encoder](../external_pretraining/vendor/ORIGIN.md)가 복원에 필요하다. Fold9/10 미사용. 반복development·단일seed 한계를 유지한다.

[비교](tables/comparison.csv), [클래스](tables/per_class.csv), [수치 차이 구간](tables/paired_deltas.csv), [출처·검증](tables/run.json), [head replay](tables/replay.json).

![학습 곡선](tables/learning.png)
