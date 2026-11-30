# 접근 A 2단계 결과와 정렬 민감도

## 결정

현재 설정의 Transformer 확장은 중단한다. **Beat-Mean을 접근 A의 참조 모델로 유지**하며, 추가 실험은 모델을 키우는 대신 발견된 crop 위치 민감도를 줄이는 대조군 하나로 제한한다. 접근 B의 12/8유도 비교는 이 점검 이후에 진행한다. 3-seed 확인은 기존 요청대로 보류한다.

## 업로드 결과 검증

모두 같은 seed 42, raw mV/train RMS, QRS 캐시, 공식 train folds 1–8 / validation fold 9, 5개 superclass, AdamW lr 3e-4/weight decay 0.01, batch 128, 최대 20 epochs/patience 5를 사용했다. Validation 2,146건/1,917명의 ID·라벨·토큰 수가 일치한다. CSV 예측에서 지표를 재계산해 저장값과 일치함을 확인했다.

새 Transformer checkpoint 3개는 각각 validation 8건을 CPU로 재추론했다. GPU CSV와의 최대 확률 오차는 2.43e-7 미만이며, 클래스·scale·QRS manifest/hash·best epoch도 일치한다. Beat-Mean은 아래 민감도 검사에서 validation 전체를 재추론했으며 최대 오차 2.96e-7 미만으로 일치했다.

| 모델 | 파라미터 | Best epoch | Macro-AUROC | Macro-AP | Fmax | HYP AUROC (STTC 없음) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Global CNN | 38,821 | 19 | 0.91769 | 0.79022 | 0.78972 | 0.85952 |
| **Beat-Mean** | **198,629** | **10** | **0.92907** | **0.81695** | 0.80233 | **0.88119** |
| Fusion-Mean | 269,701 | 7 | 0.92755 | 0.80732 | **0.80467** | 0.87151 |
| Fusion-Uniform | 269,701 | 9 | 0.91918 | 0.79514 | 0.79768 | 0.86535 |
| Beat-Transformer | 480,869 | 4 | 0.92220 | 0.80135 | 0.79807 | 0.85638 |
| Beat-Transformer-No-RR | 480,869 | 5 | 0.92551 | 0.80494 | 0.80220 | 0.87480 |
| Fusion-Transformer | 551,941 | 4 | 0.91873 | 0.79467 | 0.79209 | 0.84137 |

Fmax는 각 validation 예측에서 threshold를 탐색한 설명 지표다. 주 지표인 macro-AUROC와 함께 해석한다.

## 결과 해석

환자를 함께 재표집하는 paired bootstrap 500회, seed 42로 계산한 macro-AUROC 차이다.

| 비교 | 차이 | 95% 구간 |
| --- | ---: | ---: |
| Beat-Transformer − Beat-Mean | −0.00687 | −0.00982 ~ −0.00395 |
| Beat-Transformer-No-RR − Beat-Mean | −0.00356 | −0.00678 ~ −0.00017 |
| Beat-Transformer − No-RR | −0.00331 | −0.00630 ~ −0.00076 |
| Fusion-Transformer − Fusion-Mean | −0.00882 | −0.01199 ~ −0.00573 |

이 구간은 고정된 학습 가중치에 대한 환자 표본 불확실성이다. 학습 seed 변동이나 반복적인 validation 확인의 영향을 포함하지 않으므로, Transformer 또는 RR 자체가 일반적으로 불리하다는 결론은 내리지 않는다. No-RR도 timestamp에서 간격 정보를 추론할 수 있다.

학습 이력에서도 확장 모델의 과적합이 보인다. Beat-Transformer는 epoch 4에서 validation BCE 0.2854로 선택됐고, 이후 train BCE는 0.2511→0.1977로 감소하지만 validation BCE는 0.3197까지 높아졌다. Fusion-Transformer도 best epoch 4 이후 validation 개선이 없었다. 단순히 epoch나 용량을 늘릴 근거가 약하다.

HYP에서 차이가 특히 크다. Beat-Mean HYP AUROC/AP는 0.9113/0.6757인데, Beat-Transformer는 0.8892/0.6155, fusion은 0.8802/0.6009다. No-RR은 0.9046/0.6309로 낫지만 Beat-Mean에는 미치지 못한다.

## 추가로 실행한 위치 민감도 검사

**추가 학습 없이 저장된 Beat-Mean 가중치**로 crop 중심을 일정하게 −40/−20/0/+20/+40 ms 이동했다. 모델 신호는 그대로 두고 window 경계만 이동했으며, resampling·전압 재정규화·RR 변경은 하지 않았다.

경계 때문에 토큰 수가 달라지는 혼입을 없애기 위해, 모든 offset에서 완전한 window를 만들 수 있는 **동일한 원래 토큰**만 사용했다. 24,483개 중 24,246개가 남고, validation 2,146개 기록은 전부 유지되며 빈 토큰 기록도 없다. 비교 기준은 원본 전체 토큰 점수 0.92907이 아니라 동일 토큰을 사용한 0 ms 점수 0.92890이다.

| Crop offset | Macro-AUROC | Macro-AP |
| --- | ---: | ---: |
| −40 ms | 0.81765 | 0.62225 |
| −20 ms | 0.84553 | 0.67196 |
| 0 ms | 0.92890 | 0.81675 |
| +20 ms | 0.87563 | 0.72193 |
| +40 ms | 0.82230 | 0.63877 |

특히 CD/MI의 위치 민감도가 크다. 예를 들어 −20 ms에서 CD AUROC는 0.9317→0.8011, MI는 0.9243→0.7591이다. 이는 이번 모델이 정렬 위치에 상당히 의존한다는 직접적인 근거다. Flatten projection의 위치 의존성이나 strided convolution의 위상 민감도가 가능한 설명이지만, 원인을 분리한 실험은 아직 하지 않았다.

이 검사는 전체 토큰에 같은 offset을 준 합성 스트레스 검사다. 실제 검출기 오차의 분포나 임상적 R-peak 정확도를 측정한 결과가 아니며, 무작위 누락·가짜 검출도 다루지 않는다.

## 다음 실행: 동일 구조 + train-only crop jitter

`colab_stage3.ipynb`는 **`beat-mean-jitter` 하나**를 처음부터 학습한다.

- 기존 Beat-Mean과 같은 구조·198,629개 파라미터·초기 가중치 규칙·학습 설정을 유지한다.
- Train에서 각 토큰마다 100 Hz 기준 정수 −4~+4 sample을 독립적으로 뽑아 crop만 이동한다. 12개 유도에는 같은 이동을 적용한다.
- 경계 crop은 유효 범위로 clip하고, 원래 유효했던 토큰 수와 기록 수를 유지한다. 원 QRS cache·timing/RR·전압·시간 길이는 바꾸지 않는다.
- Validation과 best checkpoint 선택에는 **원래 위치**만 사용한다. 위치 스트레스 점수는 학습 후 고정된 가중치에 대해서만 확인한다.
- 새 이름 `a_beat-mean-jitter_qrs-v1_seed42.pt`로 저장해 기존 모델을 보존한다. 데이터 캐시의 재생성/추가 업로드는 필요 없다.

학습 후 원래 입력의 AUROC/AP와 위치 스트레스 곡선을 함께 본다. 깨끗한 입력 점수 손실이 있다면 안정성과의 tradeoff로 명시한다. 이 대조군에서도 두 목표가 개선되지 않으면 접근 A의 구조 탐색을 더 늘리지 않고 접근 B의 12유도/8유도/고정 재구성 비교로 넘어간다. 이후 lead projection/attention은 그 비교 결과를 보고 추가한다.

Train-time augmentation의 난수는 기존 seed/worker 초기화를 따른다. 같은 seed, worker 수, 소프트웨어/장치 조건에서 재실행한다. GPU 실행과 새 모델의 학습 결과는 Colab에서 확인해야 한다.

## 재현 및 산출물

```bash
python experiments/reference/beat_models/analyze.py --stage 2
python ecg/beat/check_alignment.py --output-dir outputs/reference/beat_models/stage2/alignment
```

전체 비교/환자 bootstrap/학습 곡선은 `outputs/reference/beat_models/stage2/`, 위치별 예측/점수/그림은 그 아래 `alignment/`에 생성한다. Colab 노트북은 새 모델의 validation 폴더와 두 모델의 `_alignment` 폴더, stage-3 비교 CSV/그림을 `MyDrive/ecg_checkpoints/reference/beat_models/`에 저장한다. 로컬에서는 학습하지 않았고 fold 10은 평가하지 않았다.
