# Residual head × EMA .99 factorial

완료 결과: [seed42 factorial](RESULTS.md), [고정3-seed 후속](REPRO_RESULTS.md). 아래는 실행 전 고정한 설계다.

2026-12-01 사전 설계. 사용자 요청에 따라 단독 primary 기준 미달과 조합 후보 지위를 구별한다. [EMA .99](../weight_averaging/FOLLOWUP_RESULTS.md)와 [affine/GELU residual](../nonlinear_readout/RESULTS.md)의 양의 신호가 조합에서도 유지되는지 확인한다. 확장 문맥과 별개로 원래 0.8초 입력을 사용한다.

- 기존 linear / affine residual / GELU residual의 **3개 학습 경로**, 각 경로의 online / EMA .99 **6개 checkpoint**. EMA는 첫 optimizer update 뒤 복사, 이후 매 step weight와 부동 BN buffer 평균, 정수 buffer 최신 복사다. BN recalibration과 inference ensemble은 없다.
- 각 경로는 online validation BCE patience5/max40로 종료한다. Online/EMA는 각각 자기 최소 validation BCE를 선택하되 같은 학습 예산을 공유한다. 6개 checkpoint의 시간을 합산하지 않고 3개 경로의 비용만 센다.
- Fold1–7/8 seed42, 원 raw cache/train-only RMS, paired crop ±4, uniform BCE + JS1, AdamW3e-4/wd.01/batch128, FP32 CPU4/workers2. 같은 head의 online 궤적은 기존 head 실험과 일치해야 한다. Base 초기값은 3개 head가 공유하고 residual 초기화는 RNG를 보존한다.
- 핵심 비교는 affine+EMA−linear+EMA, GELU+EMA−linear+EMA다. EMA만 쓴 경우보다 추가 가치가 있는지를 본다. 함께 각 head의 EMA−online, GELU+EMA−affine+EMA를 보고한다. Macro-AUROC가 주 지표이고 AP/class/robustness/비용을 함께 판단한다.
- **상호작용**은 `(head EMA−head online)−(linear EMA−linear online)`의 지표 차이다. 모든 모델을 같은 환자 bootstrap에서 계산해 이중 차이 구간을 얻는다. 개별 CI를 빼거나 gain을 단순 합산하지 않는다. Checkpoint 선택은 각 조건의 최소 BCE이므로 순수한 parameter averaging 연산만이 아니라 선택을 포함한 recipe 상호작용이다.
- 환자 bootstrap500의 95% 구간은 고정 seed에 조건부이고 여러 비교에 대해 보정하지 않은 탐색 구간이다. 이 factorial에서의 작은 양의 구간을 최종 확정 증거라 부르지 않는다. 방향·AP·class·offset 손실·조합 상호작용·비용으로 다음 seed/recipe 우선순위를 정한다. 음수 구간과 거의 0인 점차이도 그대로 기록한다.
- Robustness 구간은 linear EMA−online, affine+EMA−linear EMA, GELU+EMA−linear EMA, GELU+EMA−affine+EMA 네 대조다. 모든 6개 조건의 원래/offset 점수는 보존한다. Fold9/10은 이번에 쓰지 않는다.

```powershell
python tools/start_vast.py --study combo
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp
python experiments/active/residual_ema/analyze.py --checkpoint-dir checkpoints/active/residual_ema/RUN_ID
```
