# BCE 대 asymmetric supervised loss

실행과 CPU 재현 분석 완료. [결과](RESULTS.md)의 clean/offset 성능 손실로 현재 설정을 채택하지 않았다. 아래 사전 설계를 보존한다.

2026-12-01 학습 전 고정. [기존 연구 구상](../../../reports/RESEARCH_PLAN.md)의 미탐색 loss 방향이다. 앞선 조합별 가중BCE는 모든 class에 같은 record 가중치를 적용했다. 이번에는 예측별로 쉬운 음성을 낮추는 ASL을 시험한다. 기존 가중치·ranking·EMA·residual·고해상도·새 checkpoint 선택은 결합하지 않는다.

- 원0.8초/100 Hz/12-lead class-attention + two-view JS1, 동일215,461 parameters와 초기화.
- Supervised loss만 BCE 대 ASL. γ−4/γ+1, 음성확률 shift .05를 고정. Differentiable focal weight, 모든 record/label의 **mean** reduction. 값이 큰 logit에는 안정적인 log-sigmoid를 사용한다.
- [원논문](https://arxiv.org/abs/2009.14119)과 [공식 구현](https://github.com/Alibaba-MIIL/ASL/blob/main/src/loss_functions/losses.py)을 방법 근거로 삼는다. 원 검증은 다수 label 이미지이며 5-class ECG에서의 개선을 보장하지 않는다. 공식 optimized 구현의 계수/gradient 방식을 참고하지만 sum 대신 기존BCE와 같은mean을 쓴 ECG 적용이다.
- Train folds1–7/validation8, seed42, AdamW3e-4/wd.01/batch128/max40/patience5. **Validation은 두 arm 모두 unweighted BCE**이며 같은 최소BCE 규칙으로 checkpoint를 선택한다. Float32/AMP·TF32 off.
- ASL의 손실 크기가 달라지므로 고정JS1과의 상대 크기 및 실효 gradient도 바뀔 수 있다. Raw BCE와 supervised ASL을 따로 기록하여 loss 하락을 혼동하지 않는다. Coefficient/LR grid는 사후 추가하지 않는다.
- Primary asymmetric−control macro-AUROC. Macro-AP, class별AUROC/AP, Fmax, matched-token±40ms, 학습시간 보고. 환자paired bootstrap500회. 유망한 신호는 보존하되 미세튜닝보다 다음 독립 방향을 우선할 수 있다.
- Test/fold9 미사용, original control을 같은IEEE precision에서 새로 학습한다.

```powershell
python tools/start_vast.py --study asl
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp
python experiments/active/asymmetric_loss/analyze.py --checkpoint-dir checkpoints/active/asymmetric_loss/<run-id>
```
