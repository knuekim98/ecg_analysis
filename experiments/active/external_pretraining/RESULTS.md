# 외부 동결 표현 결과

2026-12-01. **외부 ST-MEM 표현의 학습 효과는 컸지만, 동결 선형 probe가 기존 A를 대체하지는 못했다.** 같은 구조 random 대비 AUROC +.127373 [.116111,.139192], AP +.223920 [.201747,.242945]다. 다음은 동일 pretrained probe 시작점에서 head-only 대 마지막 block 적응의 [별도 대조](../external_adaptation/README.md)다.

| 동결 encoder | Macro-AUROC | Macro-AP | Fmax | Feature 추출 초 | Head 적합 초 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | .780505 | .550182 | .655029 | 96.9 | 59.7 |
| Pretrained | .907877 | .774102 | .792998 | 97.1 | 45.0 |

두 조건 모두 encoder85,150,614개 parameter를 고정하고 3,845개 head계수만 학습했다. Reported 비용은 이번 feature/head 계산이며 원800epoch 외부 사전학습 비용을 포함하지 않는다. Fmax는 sample-centric validation-tuned 값이다.

Pretrained의 class별 AUROC는 CD .916161/HYP .837984/MI .922487/NORM .940006/STTC .922749. Random 대비 다섯class 차이의 탐색용 환자구간은 모두 양수다. HYP는 여전히 가장 낮고 STTC 비동반 HYP AUROC도 .791228이다. 현 A control의 같은fold AUROC .943000/AP .854637보다 낮다. 이 차이는 입력 길이·전처리·모델규모·외부표현·학습방법이 함께 달라 pretraining 자체의 손실이나 성능 상한으로 해석하지 않는다.

[사후 전압·오류 분석](ERRORS.md)에서도 외부 HYP 약점은 세 전압strata 모두에 남았다. Global z-score의 절대전압 불변성을 확인했지만, 이를 손실의 인과적 설명으로 확정하지 않는다.

## 해석과 검증

Random frozen 대조는 사전학습된 표현의 기초 효과를 보여 주며 동일 ViT의 end-to-end supervised 학습 대조는 아니다. 큰 양의 차이를 얻었다고 A와 조합하거나 distillation을 시작하지 않는다. 선형 probe에서 남은 약점을 마지막 block의 제한적 적응으로 줄일 수 있는지 먼저 확인한다. 모든 외부모델/정규화/LR grid로 확대하지 않는다.

Train1–7 14,955 ECG, development8 2,129 ECG/1,854명. 중심9초 하나/250Hz/global z-score, 고정C1 train-only scaler, fold9/10 미사용. [출처·입력·라이선스·중복 확인 범위](README.md)를 유지한다. 실제 pretraining record 명단을 이용한 개별 중복 검증까지 완료한 것은 아니다.

Bundle `checkpoints/active/external_pretraining/20261201T064214Z`, source `5ec1f55`, exit0. 16파일 전체SHA 확인. 저장된 전체validation feature/head/scaler에서 예측 재계산 최대오차 **1.53e-14 미만**이며 train-only feature mean/std도 재적합 대조했다. 원encoder의 전체 로컬 재추론은 하지 않았고, 원격에서 처음4개validation 기록을 CPU/GPU로 대조했다. 첫 작업의 BLAS oversubscription 중단은 성능 결과가 나오기 전이며 이번 source/run을 공식 결과로 보존한다.

[지표](tables/comparison.csv), [paired 구간](tables/paired_deltas.csv), [클래스](tables/per_class.csv), [재현](tables/replay.json), [출처·CPU 검사](tables/provenance.json).

![클래스별 동결 표현](tables/classes.png)
