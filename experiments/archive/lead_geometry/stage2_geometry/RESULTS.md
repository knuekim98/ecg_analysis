# B 2단계 결과: 유도 관계는 학습하지만 geometry의 추가 이득은 미확인

2026-11-30. 새 네 checkpoint와 validation/alignment exports를 직접 검증했다. 공식 fold 9의 기록 2,146건/환자 1,917명, seed 42다. Fold 10 평가와 새 모델 학습은 실행하지 않았다.

## 검증과 재현

네 checkpoint를 CPU로 validation 전체에서 다시 추론했다. 저장 확률과의 최대 절대 차이는 native `5.08e-7`, Cabrera `8.83e-7`, free attention `5.67e-7`, geometry attention `9.32e-7`였다. ID·라벨·source·박동 수, 클래스 순서, seed, 학습 설정, train RMS, QRS manifest/hash, torch version과 checkpoint 메타데이터가 일치했다.

원래 위치는 24,483개 박동이다. 정렬 검사는 다섯 offset 모두 같은 24,246개 박동/2,146개 기록인지 확인하고 저장 확률에서 AUROC/AP를 다시 계산했다. 원래 위치의 AUROC/AP/Fmax도 다시 계산했다. 비교 대상은 A mean/class-attention, B 재구성 및 새 네 후보다.

재실행:

```powershell
& 'C:/ProgramData/anaconda3/python.exe' -X utf8 -u experiments/archive/lead_geometry/analyze_results.py --replay
```

기본 산출물은 로컬 `outputs/archive/lead_geometry/stage2/`의 comparison/per_class/history/alignment/paired_deltas/cd_cohorts/summary 및 counterfactuals/geometry_coefficients 파일이다. `--replay`를 생략하면 waveform 재추론 없이 exports 검증·bootstrap·그림만 실행한다. Checkpoint SHA256은 summary에 남긴다.

## 전체 결과

| 모델 | Macro-AUROC | Macro-AP | Fmax | STTC 비동반 HYP AUROC | Shift 최저 AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| A mean-jitter | 0.931182 | 0.820768 | 0.806971 | 0.879768 | **0.916984** |
| A class-attention | **0.931701** | 0.821045 | 0.808491 | 0.876563 | 0.911224 |
| B native plane Conv | 0.930602 | 0.822420 | 0.809844 | 0.875337 | 0.907146 |
| B Cabrera plane Conv | 0.931100 | **0.823004** | **0.815216** | 0.877982 | 0.905991 |
| B free lead attention | 0.931252 | 0.822162 | 0.809375 | 0.885201 | 0.907808 |
| B geometry lead attention | 0.931292 | 0.822229 | 0.809633 | **0.885300** | 0.907766 |

Fmax는 sample-centric precision/recall의 최대 F1이며 micro/macro-F1이 아니다. 같은 validation에서 threshold를 탐색한 보조 지표다. Cabrera의 Fmax/AP 점 추정은 좋지만, 주 지표와 정렬 안정성까지 일관되게 좋아진 결과는 아니다.

환자 paired bootstrap 500회의 macro-AUROC 차이:

| 비교 | 차이 | 95% 구간 |
| --- | ---: | --- |
| Cabrera − native | +0.000498 | [−0.000451, +0.001360] |
| Geometry − free attention | +0.000040 | [−0.000014, +0.000087] |
| Free attention − A class-attention | −0.000449 | [−0.003687, +0.002596] |
| Geometry attention − A class-attention | −0.000409 | [−0.003671, +0.002659] |

모두 0을 포함한다. 고정 가중치에 조건부인 환자 표본 불확실성으로, 학습 seed 변동과 다중 탐색 선택 효과를 포함하지 않는다. Geometry의 작은 양의 차이를 검증된 개선으로 부르지 않는다. 3-seed 확인은 계속 보류한다.

## 무엇이 좋아지고 무엇이 나빠졌는가

Free attention의 클래스별 AUROC 변화는 A class-attention 대비 **CD −0.011907, HYP +0.002470, MI +0.003180, NORM +0.001086, STTC +0.002928**이다. Geometry에서도 거의 같다. 전체 평균만 정체된 것이 아니라 CD의 손실과 다른 클래스의 이득이 상쇄되었다.

CD 오류를 더 좁혀 보기 위해, SCP likelihood >0인 각 CD code 양성군을 모든 CD 음성 1,651건과 비교했다. 아래 값은 **기존 CD 출력 점수의 하위군 ranking**이며, 별도 subclass 분류기의 AUROC가 아니다. 양성군들은 겹치며 코드별 n≥20을 모두 표시했다.

| CD 양성 하위군 | n | A class-attention | B free attention |
| --- | ---: | ---: | ---: |
| LAFB | 163 | 0.975144 | 0.973398 |
| IRBBB | 112 | 0.955476 | 0.953502 |
| 1AVB | 80 | 0.920147 | 0.893920 |
| IVCD | 78 | 0.824722 | 0.789910 |
| CRBBB | 55 | 0.999813 | 0.999791 |
| CLBBB | 54 | 0.997039 | 0.991150 |

특히 1AVB/IVCD에서 손실이 크다. 이 표만으로 조기 압축, window 길이, 신호 품질 중 원인을 확정하지 않는다. 다만 후속 모델이 전체 평균만 올리면서 이 약점을 남기는지 확인할 구체적인 추적군이 생겼다.

새 네 모델의 최악 offset은 모두 **+40 ms**다. 최대 AUROC 하락은 native 0.023410, Cabrera 0.025051, free 0.023453, geometry 0.023531로, A mean 0.014077 및 A class-attention 0.020480보다 크다. 이는 고정 모델에 가한 합성 crop 이동이며 실제 검출 오차 분포의 측정은 아니다.

## 같은 학습 가중치에서 연산을 제거해 본 결과

| 고정 가중치 검사 | 원래 AUROC | 연산 제거 후 AUROC |
| --- | ---: | ---: |
| Cabrera의 두 평면 Conv mixer를 항등 연산으로 변경 | 0.931100 | 0.929067 |
| Free lead attention mixer를 항등 연산으로 변경 | 0.931252 | 0.911148 |
| Geometry attention의 bias 계수만 0으로 변경 | 0.931292 | 0.931316 |

유도 attention 자체에는 학습된 모델이 상당히 의존한다. 반면 명시적인 geometry bias의 추가 이득은 이 검사에서도 관찰되지 않았다. 네 head의 `tanh(strength)`는 사지 cosine 약 −0.032–0.015, 흉부 순서 0.018–0.235, 같은 평면 0.043–0.101이었다. 계수/attention을 임상적 중요도로 해석하지 않는다.

이 검사는 재학습 없는 counterfactual이다. Attention이 없는 모델을 처음부터 학습했을 때의 우열을 증명하지 않으며, geometry가 다른 위치/과제에서도 무의미하다는 뜻도 아니다.

## 학습 예산과 다음 결정

새 네 모델 모두 **best epoch=20/20**이다. Stage 2가 성능 정점이나 수렴을 충분히 관찰했다고 보기 어렵다. 다만 15→20 epoch의 최저 validation BCE 개선은 약 0.00015–0.00164로 작으므로, 긴 학습의 큰 향상을 예상하지 않는다. 83,861–85,845개로 파라미터가 줄었지만 저장된 학습 시간은 253–267초로, 기존 A class-attention의 256초와 비슷했다. GPU 실행 환경 전체를 기록한 비교가 아니므로 속도 우위도 주장하지 않는다.

다음은 [3단계 계획](../stage3_temporal/PLAN.md)의 **attention 위치 × geometry 유무 2×2 비교**다. 기존 post-compression attention 두 모델을 같은 60-epoch 상한으로 재학습하여 예산 효과를 확인하고, 새 두 모델은 같은 수의 파라미터로 temporal feature 압축 전에 유도 관계를 계산한다. Cabrera는 Fmax 참조로 보존하되 현재 단계에서 순서/Conv 폭 grid를 추가하지 않는다. 구조 효과와 예산 효과를 섞지 않고, CD 하위군과 +40 ms 취약성의 회복을 함께 확인한다.
