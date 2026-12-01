# 다음 독립 질문: 100 Hz에서 용량을 맞추면

2026-12-01, 계획 고정 후 [실행 코드](../encoder_capacity/README.md)를 준비했으며 **학습하지 않았다.** 같은정보250 Hz 경로는 AUROC/AP/최악offset의 양의 점 신호가 있으나 parameter가9.4% 많다. 다음은 원100 Hz의 격자와 물리적 receptive field를 유지한 채 channel 폭만 바꾸는 단일 용량 대조다. 일반적인 width grid나 여러 후보 조합이 아니다.

| 조건 | CNN channel | Kernels / strides | Parameters |
| --- | --- | --- | ---: |
| 현재100 Hz control | 12→32→64→64 | 7/5/5, 1/2/2 | 215,461 |
| 계획100 Hz width | 12→48→88→64 | 동일 | 235,485 |
| 완료250 Hz 참고 | 12→32→64→64 | 17/13/5, 1/5/2 | 235,685 |

폭48/88은 validation 결과 탐색이 아니라 완료250 Hz 모델의 parameter 예산에 맞춰 정했다. 모델 객체의 실제 count로 확인했으며200개(0.085%) 차이다. 마지막64channel×20위치→128 projection, pooling/head, .8초, 원100 Hz 정보, 약190ms receptive field는 그대로다. 250 Hz 경로는 약196ms다.

구현 시 바뀐 앞두conv/BN와 세번째conv를 제외한 초기tensors를 공유하고 새층 초기화 RNG를 분리한다. 원control부터 다시 실행해 기존weights/history/예측의 정확한 재현을 확인한다. Train1–7/val8/seed42, 원JS1/AdamW3e-4/wd.01/batch128/max40/pat5/BCE선택/float32 유지. 새로운 증강·EMA·residual·pooling shrinkage는 넣지 않는다.

Primary width100−control100 AUROC; AP/5-class/Fmax/crop robustness/시간 보조. 완료250 경로와는 환경·공통control·공통weight 초기화 검증 후에만 보조 비교한다. Parameter 수를 맞췄다고 두구조의 function class/최적화 난도가 같다는 뜻은 아니다. Width의 이득 부재도 모든 용량효과를 배제하지 않는다.

이 질문 이후에는 기존단일seed 양의 신호의 고정recipe 재현 우선순위를 다시 판단한다. 새 최고점만 보고 channel grid나 결합을 확대하지 않는다. Fold9/10은 사용하지 않는다.
