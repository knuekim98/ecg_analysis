# 1.2초 입력의 추가 문맥 대조

2026-12-01 사전 설계. 목표는 계속 5-superclass다. 기존 R−300..R+500 ms에 앞/뒤 200 ms를 추가한 `R−500..R+700 ms`의 정보 가치를 검증한다. [입력 감사](../../reference/context_windows/FINDINGS.md)의 일부 P/T 누락은 동기이며 성능 개선의 증거는 아니다. 이전 global/fusion 결과도 모든 문맥 가설을 부정하지 않지만 성공을 가정하지 않는다.

| Arm | Input | Parameters |
| --- | --- | ---: |
| anchor | 동일 loader의 중앙 80 samples만 사용, 기존 JS | 215,461 |
| control/padded | 120 samples, 바깥 20+20을 0 처리 | 297,381 |
| real | 120 samples 실제 관측 파형 | 297,381 |

두 120-sample 모델은 모든 초기 tensor가 같다. Flatten projection은 64×20→128에서 64×30→128로 늘리고 중앙 20 bin은 원 초기값, 바깥 10 bin은 0으로 시작한다. 초기화 뒤 RNG를 복원한다. Conv/attention/head는 세 조건에서 동일 초기값이다. Padded와 real은 입력이 다르므로 최초 출력을 같다고 주장하지 않는다. Anchor는 이전 JS의 중앙 crop/출력을 정확히 재현해야 한다. 추가 용량은 padded/real의 matched 대조로 통제한다.

- 원래 80-sample complete token ID를 보존한다. Train 두 view의 crop 난수와 중심 clip 범위(30..950)를 그대로 유지한다. 120-sample 배열에서 기록 경계 밖은 observed mask로 0 처리하며 edge 때문에 token을 추가 삭제하지 않는다. Mask는 입력을 0 처리하는 데만 사용하고 새 channel로 넣지 않는다.
- Matched robustness도 기존 80-sample ±4 safe token 집합을 유지하고 같은 0/±20/±40 ms에서 비교한다. 두 view에는 각각의 sample mask를 사용한다. 새로운 디스크 cache는 필요 없다.
- Train 1–7/val 8, seed42, train-only RMS, uniform two-view BCE + JS1, AdamW 3e-4/wd.01/batch128, FP32, CPU4/workers2, max40/patience5, 각 arm 최소 원래-window 비가중 val BCE 선택.
- Primary **real−padded macro-AUROC**. 보조는 real−anchor 및 anchor−padded, AP/각 class/BCE/Fmax/offset. 환자 paired bootstrap500을 사용한다. Fmax는 sample-centric validation-tuned 값이다.
- Primary AUROC CI 하한>0와 AP 점차이≥0, class/최악-offset 구간 전체가 음수가 아닌 경우 강한 후속 근거로 분류한다. CI가 0을 포함해도 점차이·AP·robustness·비용이 일관적이면 유망 후보로 보존한다. Real이 padded보다 높아도 anchor보다 낮으면 새로운 기준으로 바로 채택하지 않는다. 반대 방향 CI와 실제 손실도 보고한다.
- 이번 범위는 세 조건 한 seed다. Fold9/10과 EMA/residual 조합은 별도 실험이다. 구조/입력 내용을 동시에 바꾼 unpaired 비교로 결론내리지 않는다.

```powershell
python tools/start_vast.py --study context
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp
python experiments/active/extended_context/analyze.py --checkpoint-dir checkpoints/active/extended_context/RUN_ID
```
