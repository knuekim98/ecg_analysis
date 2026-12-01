# Asymmetric loss 단독 대조 결과

2026-12-01. **현재 ASL 설정은 원BCE+JS보다 clean/offset 성능이 낮아 채택하지 않는다.** ASL 계수나 LR grid를 이어 돌리지 않고 [same-beat latent 초기화](../latent_pretraining/README.md)로 넘어간다. 입력 대역 대조는 별도로 준비 중이다.

## 고정 비교와 결과

[사전 설계](README.md): 원class-attention/215,461 parameters와 동일 초기화, train1–7/val8, seed42, two-view JS1, AdamW3e-4, float32/TF32 off. Supervised BCE 대 ASL(γ−4/γ+1/clip.05)만 변경하고 두 arm 모두 unweighted validation BCE로 선택했다. Fold8의2,129기록/1,854환자에서 비교했다.

| 모델 | AUROC | Macro-AP | Fmax | 최악 offset AUROC | Best/종료 epoch | 학습 시간 |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| BCE control | .943000 | .854637 | .827761 | .939758 | 18/23 | 183.5초 |
| ASL | .936260 | .847007 | .823635 | .933931 | 36/40 | 314.4초 |

Primary ASL−control AUROC **−.006740 [−.011038,−.002481]**, AP −.007630 [−.015512,+.000797]. 최악 offset AUROC는 **−.005827 [−.009948,−.001836]**이다. 동일환자를 묶은500회 탐색 bootstrap 구간이며 다중실험 선택 보정이나 seed 변동을 포함하지 않는다.

모든 superclass의 AUROC 점추정치가 낮았다. HYP −.017055 [−.029092,−.006412], STTC −.007927 [−.013747,−.002192], NORM −.004309 [−.009025,−.000240]의 구간이 음수다. CD/MI 차이는 각각−.001487/−.002924로 불확실했다. STTC 비동반 HYP AUROC도 .910506→.881507로 낮았다.

## 해석과 한계

ASL은0.5 threshold의 false negative를 줄인 대신 false positive가 늘었고, Fmax threshold도 .2915→.5420으로 이동했다. Validation BCE는 .2433→.3950이다. 하지만 **단순 threshold 이동만으로 AUROC 하락을 설명할 수 없다.** 현재recipe에서 양성·음성 순위도 나빠졌다. Validation에서 탐색한 sample-centric Fmax와 고정threshold precision/recall은 분리해 해석한다.

Matched zero→worst 하락폭은 .003290→.002255로 작아졌지만 그 차이 구간 [−.002867,+.001107]은0을 포함한다. 더 낮은 clean 점수에서 하락폭만 작아진 것을 robustness 개선으로 채택하지 않는다. 모든 offset의 절대 AUROC가 control보다 낮다.

이 결과는 현재 계수·mean reduction·고정JS1·BCE selection·최대40epoch의 결과다. ASL의 supervised gradient 크기와 JS 상대 기여가 BCE와 같지는 않으며, candidate는40epoch 예산까지 사용했다. 따라서 모든 ASL, 불균형 처리 또는 더 긴 학습이 무효라는 결론은 아니다. 다만 현재손실과1.71배 분류 학습 비용을 고려하면 이 설정을 다른 후보와 조합할 근거가 없다. Epoch 연장을 성공 가정으로 추가하지 않는다.

## 검증과 보존

Bundle `checkpoints/active/asymmetric_loss/20261201T041228Z`, source`699d881`, 학습/평가 exit0. 38개 파일을 SHA 검증 후 회수했다. 두 checkpoint의 CPU 재추론 최대 확률 차이는1.08e-6 이하이며 normalization/QRS/같은 환자·token 집합과 최소BCE 선택을 확인했다. Fold9/10 미사용. [비교표](tables/comparison.csv), [클래스](tables/per_class.csv), [paired 구간](tables/paired_deltas.csv), [robustness 구간](tables/robustness_paired_deltas.csv), [재현 검사](tables/replay.json)를 보존한다.

![학습 곡선과 이동 민감도](tables/audit.png)
