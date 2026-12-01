# Pooling 이후 비선형 readout 대조

실행 완료: [결과와 후속 결정](RESULTS.md). GELU의 primary AUROC 차이와 GELU−affine 차이 구간에 0이 포함돼 기존 head를 유지한다. 두 residual 조건의 AP 개선 신호는 보존한다. 아래는 실행 전 고정한 설계다.

2026-12-01 사전 설계. [직전 가중 BCE 실험](../class_balance/RESULTS.md)은 HYP 일부 오류를 줄였지만 전체 AUROC와 STTC/offset 성능에 손실을 줬다. 데이터 기여와 JS는 원래대로 유지하고, 이번에는 pooled feature를 진단으로 읽는 head만 바꾼다. 전체 모델은 이미 비선형이며 **추가적인 post-pooling 비선형성**의 이득이 가설이다. 기존 모델이 선형이거나 head가 병목이라는 결론은 아니다.

## 고정 대조

| 조건 | 기존 128→5 head에 더할 경로 | 파라미터 |
| --- | --- | ---: |
| control | 없음 | 215,461 |
| affine | 클래스마다 128→32→Identity→1 residual | 236,266 |
| gelu | 클래스마다 128→32→GELU→1 residual | 236,266 |

각 클래스의 attention-pooled 128차원 벡터에 별도 경로를 적용한다. 위 표의 표기는 첫 Linear 뒤 activation, 마지막 Linear 순서다. Affine 경로의 합성은 pooled feature에 대해 여전히 affine이므로 추가 파라미터화/최적화의 대조다. 두 후보는 파라미터 수와 초기 tensor가 같고, 마지막 Linear만 weight/bias 0으로 초기화한다. 기존 encoder/attention/head와 최초 출력은 세 조건에서 동일하다. 추가 초기화는 RNG를 복구하며 dropout을 추가하지 않는다. 추가 용량은 20,805개(+9.66%)다.

- Train folds 1–7, validation 8, seed 42. Raw mV/train-only 공통 RMS, 100 Hz/0.8초/같은 QRS cache, two-view crop ±4 samples를 유지한다.
- Uniform BCE + Bernoulli JS 계수 1, AdamW LR 3e-4/wd .01/batch 128, FP32, CPU threads 4/workers 2. 최대 40 epoch, 원래 window의 비가중 validation BCE patience 5, 각 조건의 최소 BCE checkpoint를 선택한다. 같은 초기 base 상태·shuffle·crop RNG이며 종료 시점은 달라질 수 있다.
- **Primary는 GELU−control** macro-AUROC. AP 점차이 ≥0, 5개 class AUROC 구간 전체가 음수가 아님, worst-offset AUROC 구간 전체가 음수가 아님을 보호 조건으로 둔다. 환자 paired bootstrap 500회의 primary 95% 구간 하한 >0 및 모든 보호 조건을 만족할 때만 추가 seed 후보로 올린다.
- Affine−control과 GELU−affine은 보조 대조다. **비선형성 자체의 이득**은 GELU−affine AUROC 구간 하한 >0일 때만 지지된다고 기록한다. Affine이 더 높다고 사후 primary를 바꾸지 않는다. Secondary 구간은 다중 비교 보정 없는 탐색 결과다.
- 원래 AUROC/AP/BCE, 클래스별 지표, validation-tuned sample-centric Fmax와 matched token 0/±20/±40 ms 성능을 기록한다. Fmax는 micro-F1과 다르다. 매 bootstrap에서 offset별 지표와 최솟값을 다시 계산한다.
- 실패 시 즉시 activation/width grid로 확장하지 않는다. EMA 0.99는 추후 조합 후보로 보존하되 이번에는 사용하지 않는다. Fold 9/10, 새 label/cache, 추가 seed도 이번 범위에 없다.

## 근거의 범위

[Ilse et al., ICML 2018](https://proceedings.mlr.press/v80/ilse18a.html)의 학습 가능한 MIL pooling과 [He et al., CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)의 residual formulation을 일반적인 설계 근거로 참고했다. 위 5-class ECG readout의 폭·초기화·대조는 본 프로젝트의 가설이며, 두 논문이 이 구조의 ECG 성능이나 임상적 이득을 입증한 것은 아니다.

## 실행

```powershell
python tools/start_vast.py --study head
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp
python experiments/active/nonlinear_readout/analyze.py --checkpoint-dir checkpoints/active/nonlinear_readout/RUN_ID
```

기존 자동화를 재사용한다. 각 실행의 소스 commit/환경/캐시 SHA/base 초기값 SHA를 기록하고, 다운로드는 모든 파일 SHA를 대조한다. 로컬에서 checkpoint를 CPU로 재추론하고 저장 예측과 비교한다. 원본 weight/예측은 checkpoints에, 분석 산출물은 outputs에 보존한다.
