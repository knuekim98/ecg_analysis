# 같은 100 Hz 가중치에서 소스 변환 민감도

2026-12-01, 결과 전 고정. [250 Hz 대조](../../active/input_resolution/RESULTS.md)는 추가 고주파 대역의 이득을 보이지 않았지만 두250 Hz 경로의 점수는 기존100 Hz보다 높았다. 원인 중 하나인 제공100 Hz 대 직접500→100 Hz 변환을 저비용으로 점검한다.

원 class-attention+JS1 control의 가중치·RMS·QRS·beat mask를 고정한다. Validation8 전체에서 (a) 공식 제공100 Hz, (b) 원500 Hz→100 Hz의 Kaiser5 polyphase/line padding을 비교한다. 새 정규화나 peak 검출, 학습, 가중치 조합은 하지 않는다. B 입력을 다시250 Hz로 보간한 값이 이미 검증한 low250 캐시와 각 record별로 정확히 같은지도 확인한다.

Primary B−A macro-AUROC, 보조 macro-AP/5-class/기존 방식Fmax/500회 환자 paired 구간. 원 예측을 CPU로 재현하고 동일ID/label/token 수를 검증한다. Fold9/10 원신호·예측은 사용하지 않는다.

**이 검사는 test-time input 교체의 민감도다.** 작은 차이나 손실은 새 입력으로 처음부터 학습했을 때의 효과를 배제하지 않는다. 반대로 양의 차이도250 Hz 구조의 이득 전체를 설명하지 않는다. 새 형식으로 학습할 필요가 있는지 판단하는 진단이며 새로운 최고 모델로 채택하지 않는다.

```powershell
python experiments/reference/input_source/analyze.py --checkpoint checkpoints/active/morphology_experts/20261201T060048Z/experts_beat-expert-control_qrs-v1_seed42.pt
```
