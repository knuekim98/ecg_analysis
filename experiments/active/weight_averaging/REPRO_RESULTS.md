# EMA 0.99: 고정 설정 3-seed 결과

후속 완료: [fold-9 확인 및 decay 민감도](FOLLOWUP_RESULTS.md). 아래는 내부 3-seed 결과와 당시 결정을 보존한다.

2026-12-01. **EMA의 AUROC·AP·이동 후 최저 AUROC 개선이 세 seed 모두에서 반복됐다.** 평균 EMA−online 차이는 AUROC +0.001837, AP +0.004879이며, 환자+seed bootstrap 95% 구간도 모두 0보다 높았다. 사전 진행 기준을 통과했으므로 다음 우선순위는 **설정을 그대로 유지한 fold-9 확인**이다. 이번 실행은 내부 fold-8 3-seed까지이며 기존 fold-9 대표 모델은 유지한다.

## 비교 조건과 실행

- [사전 설계](REPRO_PROTOCOL.md). Seeds **42, 43, 44**. Seed 42 원본 `20261130T220335Z`를 보존해 재사용하고, 43/44에서 **각각 한 번의 최적화 경로**로 online과 EMA를 함께 생성했다. 예측 ensemble이 아니다.
- 결과: `checkpoints/active/weight_averaging/20261130T223142Z/seed42|seed43|seed44/`.
- 새 source `528fa3fde40c3a1595191c1eb0e63282a938fd31`. 원본 seed 42 source `bcd0deea4af66dccdbb753d51ece5e882c25b9c0`와 학습 관련 12개 파일이 같은지 검사했다. 초기 state는 seed 내 두 출력에서 같고 seed 간에는 다르다.
- Folds 1–7 학습 14,955 ECG/12,969명, fold 8 검증 2,129 ECG/1,854명. Train-only 공통 RMS 0.23306422 mV, raw 100 Hz 입력과 기존 QRS/0.8초 beat cache를 유지했다.
- 215,461-parameter class-attention, two-view BCE + JS weight 1, jitter ±4 samples, AdamW LR 3e-4 / weight decay .01 / batch 128. RTX 3090, PyTorch 2.14.1+cu130, FP32, workers 2 / CPU threads 4.
- EMA decay .99, 첫 optimizer step 복사, 이후 매 step 평균. Float BN buffer도 평균하고 정수 counter는 최신 값을 복사했다. BN 재적합은 하지 않았다. Online validation BCE patience 5 / 최대 40 epoch로 공유 예산을 정하고 각 출력은 그 범위의 최소 validation BCE에서 선택했다.
- **신규 학습 경로 2개, 합계 401.36초(6분 41초)**. 평가·bootstrap·전송은 제외한다. Seed 42의 원래 공유 학습 200.75초까지 포함한 세 경로 합계는 602.11초다. 두 checkpoint에 중복 기록된 공유 시간을 두 번 더하지 않았다.

## Seed별 결과와 평균

모든 차이는 EMA − online이다. 평균은 개별 seed에서 계산한 지표의 산술평균이다.

| Seed | Online AUROC | EMA AUROC | Δ AUROC | Δ AP | Δ 최악 offset AUROC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 (재사용) | 0.943004 | 0.944535 | +0.001531 | +0.004820 | +0.002221 |
| 43 | 0.942952 | 0.945074 | +0.002123 | +0.005079 | +0.001947 |
| 44 | 0.942967 | 0.944826 | +0.001859 | +0.004739 | +0.002107 |
| 평균 | **0.942974** | **0.944812** | **+0.001837** | **+0.004879** | **+0.002092** |

신규 seed 43/44만의 평균 차이도 AUROC +0.001991, AP +0.004909, 최악 offset +0.002027이다. 첫 seed의 유리한 관측에만 의존한 평균은 아니었다. BCE도 세 seed 모두 감소했다.

| 지표 | Online 평균 ± seed SD | EMA 평균 ± seed SD | 평균 paired 차이 ± SD |
| --- | ---: | ---: | ---: |
| Macro-AUROC | 0.942974 ± 0.000027 | 0.944812 ± 0.000270 | +0.001837 ± 0.000297 |
| Macro-AP | 0.855512 ± 0.001113 | 0.860391 ± 0.001035 | +0.004879 ± 0.000177 |
| Validation BCE | 0.243040 ± 0.000219 | 0.239265 ± 0.000439 | −0.003776 ± 0.000230 |
| 최악 offset AUROC | 0.939664 ± 0.000402 | 0.941756 ± 0.000368 | +0.002092 ± 0.000138 |
| Sample-centric Fmax | 0.828727 ± 0.002288 | 0.832054 ± 0.000536 | +0.003327 ± 0.001893 |

SD는 seed 3개의 표본 표준편차(ddof=1)이며 신뢰구간이 아니다. Online AUROC의 매우 작은 SD를 일반적인 안정성으로 해석하지 않는다. Fmax는 각 validation에서 threshold를 고른 sample-centric 값으로 micro-F1과 다르다. BCE 하락만으로 calibration 전반의 개선을 주장하지 않는다.

| 클래스 | 평균 Δ AUROC | 평균 Δ AP | AUROC 상승 seed 수 |
| --- | ---: | ---: | ---: |
| CD | +0.002768 | +0.005247 | 3/3 |
| HYP | +0.002196 | +0.008623 | 2/3 |
| MI | +0.003103 | +0.006528 | 3/3 |
| NORM | +0.001091 | +0.001287 | 3/3 |
| STTC | +0.000030 | +0.002712 | 2/3 |

AP는 모든 클래스·seed에서 높았다. HYP의 평균 개선도 관찰됐지만 seed 42에서는 AUROC가 낮았고 STTC의 평균 AUROC는 거의 같았다. STTC 비동반 HYP의 AUROC 차이는 seed 42/43/44에서 각각 −0.001867/+0.005655/+0.003953이었다. HYP 약점을 일관되게 해결했다고 보지는 않는다. 클래스별 표는 다중 비교 보정 없는 기술 통계다.

## 불확실성과 학습 예산

같은 환자를 모든 seed·조건에 공통으로 재표집했다. 환자+seed 구간에서는 paired seed도 3개 복원추출하고 각 seed의 지표 차이를 평균했다. 두 방식 모두 bootstrap 1,000회 percentile 95% 구간이다.

| 평균 차이 | 점 추정 | 환자 재표집, 세 seed 고정 | 환자 + seed 재표집 |
| --- | ---: | --- | --- |
| Macro-AUROC | +0.001837 | [0.001134,0.002537] | **[0.000899,0.002787]** |
| Macro-AP | +0.004879 | [0.003223,0.006468] | **[0.002738,0.007050]** |

![Seed별 차이와 환자+seed 평균 구간](../../../reports/figures/ema_repro.png)

그림의 개별 seed 구간은 환자 bootstrap 500회, 평균 구간은 환자+seed 1,000회다. 같은 fold의 반복이므로 독립적인 환자 검증 3회는 아니다. Seed 42는 후속 선택의 계기였고 fold 8은 누적 개발 자료다. 세 seed의 탐색적 SD/bootstrap으로 선택 편향이나 새로운 기관의 분포 차이를 제거할 수 없다.

| Seed | Online best epoch | EMA best epoch | 공유 종료 epoch | EMA best가 예산 경계 |
| --- | ---: | ---: | ---: | --- |
| 42 | 18 | 23 | 23 | 예 |
| 43 | 20 | 21 | 25 | 아니오 |
| 44 | 18 | 23 | 23 | 예 |

EMA는 2/3 seed에서 마지막 허용 epoch가 선택됐다. 이번에는 사전에 고정한 online 조기 종료 예산을 연장하지 않았다. 따라서 EMA의 최적 학습 길이는 미확정이다. 비교 대상은 동일 epoch의 state만이 아니라 같은 예산 내 각자의 BCE-best checkpoint를 고르는 두 방식이다. Weight 평균과 BN buffer 평균의 기여도 분리하지 않았다.

## Crop 이동 평가

같은 token을 유지한 0/±20/±40 ms 중 최악 AUROC와 nonzero-offset 평균 AUROC가 세 seed 모두 높았다. 각 seed의 환자 bootstrap 500회 구간도 모두 양수였다. 따라서 **이동 후 절대 성능 개선**은 반복됐다. 하지만 matched-zero에서 최악 offset으로의 하락폭 감소는 별개의 결과다.

| Seed | Δ 최악 offset AUROC [95% 구간] | Δ matched-zero → 최악 하락폭 [95% 구간] |
| --- | --- | --- |
| 42 | +0.002221 [0.000785,0.003192] | −0.000728 [−0.001399,0.000401] |
| 43 | +0.001947 [0.000834,0.003221] | +0.000208 [−0.000397,0.000717] |
| 44 | +0.002107 [0.000797,0.003485] | −0.000258 [−0.001076,0.000656] |

하락폭 차이는 음수일수록 작은 하락인데 부호가 seed마다 달랐고 모든 구간이 0을 포함했다. 평균 하락폭 차이 −0.000259 ± seed SD 0.000468을 원래 성능 상승과 독립적인 위치 민감도 감소로 주장하지 않는다. 원래 crop와 matched-zero는 경계 token 구성이 다르며, 합성 위치 이동은 임상 잡음·실제 QRS 검출 실패 전체를 평가하지 않는다.

## 결정

세 seed 모두 AUROC 상승, 환자+seed AUROC 구간 하한 >0, AP 및 최악 offset 평균 비감소/최소 2-seed 비감소 조건을 **모두 통과**했다. [판정 원본](tables/repro_decision.json)에 각 조건을 남겼다.

1. 다음은 **folds 1–8 학습 / fold 9 검증의 online–EMA 동일 경로 확인**이다. Decay .99, BN 처리, JS, LR와 online patience를 유지한다. 계수·epoch 정책을 먼저 탐색하지 않는다.
2. Fold 9 확인 전에는 기존 two-view JS 대표를 교체하지 않는다. 이번 fold-8 평균 0.944812를 기존 fold-9 0.932091이나 문헌 test AUROC와 직접 순위 비교하지 않는다.
3. Baseline 전체의 3-seed 확인은 별도 보류 상태이며, **이번에 fold 9/10 학습·평가는 수행하지 않았다**.

## 검증과 결과 파일

원격 작업은 exit code 0으로 완료됐다. SSH 스트리밍 전송이 두 번 끊기고 SCP도 느려 분할 전송을 시도했으며, 최종적으로 기존 Python SSH 도구의 SFTP로 압축 파일을 내려받았다. 압축 내부와 최종 추출본의 **118개 파일 모두 원격 SHA-256과 일치**했다. 완료 후 중복 로컬 다운로드 프로세스만 종료했다. 원격 결과와 인스턴스는 유지했다. 재사용 seed 42의 **38개 파일**은 이전 로컬 원본 및 provenance와도 모두 일치했다.

전체 테스트 **128개 통과**. Seed 전달·고정 source·reference 보호·공유 최적화 경로 검증·paired 집계·원격 연결을 확인했다. 여섯 checkpoint의 로컬 CPU replay에서 ECG ID/label/token 수·split·metadata가 모두 일치했고 최대 확률 오차는 **1.01e-6**이었다. 각 seed의 crop robustness bootstrap 500회도 정상 완료했다. Audit 원본은 `outputs/active/weight_averaging/20261130T223142Z/seed42|seed43|seed44/`에 보존했다.

평균과 SD를 seed별 표에서 다시 계산하고 그림·문서 링크를 확인했다. 보고서 그림의 눈금 간격만 읽기 쉽게 조정했으며 통계 원본은 변경하지 않았다. [Checkpoint 목록](../../../reports/CHECKPOINTS.md)은 **66개 파일**로 갱신했다. 복사한 seed 42 두 checkpoint는 새 학습으로 세지 않는다.

집계: [seed별](tables/repro_per_seed.csv), [모델 평균](tables/repro_model_summary.csv), [paired 평균 차이](tables/repro_delta_summary.csv), [bootstrap](tables/repro_bootstrap.csv), [클래스별](tables/repro_per_class.csv), [seed별 paired 구간](tables/repro_paired_deltas.csv), [robustness](tables/repro_robustness.csv), [진행 기준](tables/repro_decision.json). 전체 weight·record별 예측·환경·hash는 위 checkpoint 경로에 보존한다.
