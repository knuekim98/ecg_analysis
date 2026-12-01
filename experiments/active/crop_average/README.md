# 고정 3-crop probability average

2026-12-01 사전 설계. Residual×EMA 결과를 보기 전에 정한 저비용 추론 대조다. 새 학습 없이 해당 실험의 6개 checkpoint에 같은 규칙을 적용한다. 현재 JS가 crop 이동을 줄여도 민감도가 남고, 문헌 benchmark에도 multi-window 추론이 있으므로 평균화의 추가 가치를 확인한다. 해당 논문의 2.5초 window/max 집계와는 다른 방법이다.

- Fold8만 사용한다. **3 views = −20/0/+20 ms의 확률 산술평균**, equal weight를 고정한다. Max/logit 평균/다른 폭이나 계수 탐색 없음.
- 기존 alignment exports의 ±40 ms까지 안전한 동일 token 집합을 사용한다. 비교 control은 같은 집합의 0ms다. 원래 모든 token의 validation 결과를 별도 anchor로 남겨, 경계 token 제외와 평균화 효과를 혼동하지 않는다.
- Primary는 **linear EMA .99의 평균 추론−중앙 crop macro-AUROC**, AP/class/Fmax와 나머지 5개 모델은 보조 분석이다. 확정적 성공 조건보다 비용과 일관된 양의 신호를 확인한다. 환자 paired bootstrap500, 여러 보조 비교의 구간은 보정하지 않는다.
- 이동 검사는 **중심 −20/0/+20 ms** 세 조건만 비교한다. 각 중심에서 다시 ±20 ms 평균을 내므로 기존 −40..+40 exports로 계산 가능하다. 이 3조건의 worst를 기존 5조건 worst와 직접 비교하지 않는다. ±40 중심의 평균 추론 robustness는 아직 평가하지 않는다.
- 학습 0회, 배포 시 모델 forward3회. 저장 예측의 reuse라 계산 시간이 실제 inference latency를 뜻하지 않는다. Fold9/10·threshold 기반 recipe 탐색·추가 모델 조합 없음. Fmax는 기존 정의대로 validation에서 최대화한 기술 지표다.

```powershell
python experiments/active/crop_average/analyze.py --checkpoint-dir checkpoints/active/residual_ema/RUN_ID
```
