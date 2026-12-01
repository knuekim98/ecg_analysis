# Checkpoint 선택 기준 대조

2026-12-01 실행 전 고정. [계획](../../../reports/NEXT_STUDY.md)에 따른 독립 대조다.

- 모델: 원 0.8초 class-attention + two-view JS=1, 215,461 parameters. EMA·추가 residual·crop 평균 없음.
- Train folds1–6, 선택/early stopping fold7, 모든 선택 확정 후 평가 fold8. Folds9/10 미사용.
- AdamW 3e-4, weight decay .01, batch128, 최대40 epoch, **fold7 BCE patience5**. 단일 seed42 학습 궤적에서 최소 BCE / 최대 AUROC / 최대 AP checkpoint. 동점이면 첫 epoch.
- Float32, AMP/TF32 off. 정규화는 folds1–6의 공통 RMS. 같은 QRS/token 정의.
- Primary: fold8 **AUROC 선택 − BCE 선택의 macro-AUROC**. AP 선택은 보조 대조이며 primary를 사후 교체하지 않는다.
- Macro-AP, 5-class별 점수, Fmax, matched-token ±40ms 강건성, 시간도 보고. Fmax는 평가 자료에서 찾는 진단용 지표이며 고정 threshold 성능이 아니다.
- 환자 단위 paired bootstrap500회. 양의 point estimate와 CI·class/AP/강건성 방향을 함께 보고 후속 seeds43/44 여부를 결정. 누적 개발 선택 편향이나 seed 불확실성을 단일 seed CI로 해결했다고 주장하지 않는다.

```powershell
python tools/start_vast.py --study select
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp
python experiments/active/checkpoint_selection/analyze.py --checkpoint-dir checkpoints/active/checkpoint_selection/<run-id> --output-dir experiments/active/checkpoint_selection/tables
```

`run.py`는 세 checkpoint를 먼저 저장한 뒤 fold8 원래 crop 및 이동 예측을 내보낸다. `analyze.py`는 실제 patient/record 분리, train-only RMS, 공유 학습 이력/종료 규칙, 선택 epoch, checkpoint→예측 CPU 재현을 검증한다. 이번 학습 fold 수가 이전1–7 대조와 다르므로 과거 점수와 직접 차분하지 않는다.
