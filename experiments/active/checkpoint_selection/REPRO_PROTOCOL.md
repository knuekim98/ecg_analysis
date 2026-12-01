# 선택 기준 고정 3-seed 확인

Seed42 분석 후, seeds43/44 학습 전 2026-12-01 고정. [원설계](README.md)의 모델·fold·RMS·LR·BCE patience·precision·세 선택 기준을 그대로 유지한다. 추가 조합이나 계수/기간 탐색 없음.

총3개 seed의 별도 trajectory에서 세 checkpoint를 비교한다. Seed별 clean AUROC/AP와 worst-offset, class별 변화, 동일 seed 대조의 평균·범위·양의 방향 수를 보고한다. Primary는 계속 **AUROC선택−BCE선택 macro-AUROC**이고 AP선택은 사전 보조 비교로 남긴다.

환자를 두 방법과 모든offset에서 함께 재표집하고 seed도 함께 재표집한1,000회 구간을 추가한다. 세seed의 모집단 대표성은 제한적이며 실험/선택 편향 보정으로 해석하지 않는다. 평균효과·seed방향·AP/class손실·비용을 함께 보고 정책 후보의 지위를 결정한다. AP의 단일seed 성과만으로 primary를 재정의하지 않는다.

```powershell
python tools/start_vast.py --study select-repro
```

기존 seed42 bundle은 그대로 보존하고 새 bundle에는 seeds43/44만 생성한다. 평가/학습 범위는 folds1–8이고 folds9/10은 열지 않는다.
