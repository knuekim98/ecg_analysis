# 대표 파형 보조 경로 결과

2026-12-01. 실행 `20261130T164013Z`, source `9dd7097`, Vast RTX 3090 / torch 2.14.1+cu130 / CPU threads 4 / workers 2. Train folds 1–8, validation fold 9의 2,146 ECG/1,917명, seed 42. Fold 10은 사용하지 않았다.

**평균·중앙값 보조 경로를 채택하지 않고 기존 two-view JS 모델을 유지한다.** AUROC 차이는 사실상 0에 가깝고 AP 상승도 환자 bootstrap 구간에 0을 포함한다. 중앙값이 평균보다 유리하다는 근거도 없다. 같은 설정을 사후 grid로 늘리지 않는다.

| 조건 | Macro-AUROC | Macro-AP | Sample-centric Fmax | 최악 offset AUROC | 분류 학습 초 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 기존 JS control | 0.932089 | 0.826145 | 0.812495 | 0.928893 | 177.6 |
| 평균 파형 보조 | 0.932103 | 0.826989 | 0.813155 | 0.928886 | 206.6 |
| 중앙값 파형 보조 | 0.932066 | 0.826604 | 0.812257 | 0.928882 | 207.7 |

세 조건 모두 20 epoch에서 early stopping, 최소 validation BCE인 epoch 15를 선택했다. Best BCE는 각각 0.2648/0.2645/0.2647이다. Template 연산으로 이 실행의 학습 시간은 약 16–17% 늘었다. 시간은 한 실행의 측정값이며 반복 속도 benchmark는 아니다. Fmax는 validation에서 threshold를 선택한 sample-centric 지표로 micro-F1이 아니다.

## 사전 지정 대비

환자 단위 paired bootstrap 500회, 95% 구간:

| 대비 | AUROC 차이 [구간] | AP 차이 [구간] |
| --- | --- | --- |
| mean − control | +0.000015 [−0.000361, +0.000394] | +0.000844 [−0.000280, +0.002136] |
| median − control | −0.000023 [−0.000324, +0.000303] | +0.000460 [−0.000444, +0.001324] |
| median − mean | −0.000038 [−0.000282, +0.000190] | −0.000384 [−0.001125, +0.000336] |

모든 클래스별 AUROC 대비도 구간에 0을 포함했다. Mean의 HYP AUROC +0.000260, MI −0.000164, NORM −0.000339 같은 변화는 확정적인 개선/악화로 구분할 수준이 아니다. STTC 비동반 HYP AUROC도 control 0.877649, mean 0.878582, median 0.878002로 작은 변화였다.

선택된 mean/median 모델의 gate 원시 값은 약 0.10–0.14로 학습돼 0에 머물지는 않았다. 보조 경로가 작동하지 않은 구현으로 설명할 결과는 아니며, 공유 encoder가 얻는 정보가 기존 beat 집계와 중복된다는 가설이 가능하다. 다만 중복 정보를 직접 분리해 입증한 분석은 아니다.

최악 offset은 셋 모두 +40 ms였다. Matched-zero→최악 하락은 0.003145/0.003171/0.003110으로 유사했다. 개별 beat 경로를 보존한 평균·중앙값 입력은 이 공유 encoder/잔차 구성에서 clean 성능이나 crop robustness의 실질적인 이득을 보이지 않았다. 다른 대표 박동 생성법 또는 독립 encoder까지 무효라고 일반화하지 않는다.

별도 환자 bootstrap에서 최악 offset AUROC의 mean−control 차이는 −0.000007 [−0.000269, +0.000574], median−control은 −0.000012 [−0.000270, +0.000524]였다. 비영 offset 평균 및 matched-zero→최악 하락의 세 대비도 모두 구간에 0을 포함했다.

![Crop robustness and learning curves](../../../reports/figures/template_morphology_audit.png)

## 결정과 해석의 범위

새 기준 모델로 교체하지 않는다. 작은 모델 차이를 찾는 반복 튜닝보다, 다음 구조 변경이 겨냥할 오류 집단과 부족한 입력 정보를 먼저 특정하는 것이 우선이다. 원래 계획의 전압·폭·RR 같은 정량 형태 정보 및 신호 품질별 오류 분석은 후보로 남긴다. 이 결과만으로 더 큰 모델이나 새로운 전처리의 효과를 보장하지 않는다.

이 구간은 고정 weight의 환자 표본 불확실성이다. Seed 변동·여러 대비·반복 fold-9 선택 편향을 보정하지 않는다. 3-seed는 보류하며, 테스트 fold는 최종 설정이 확정될 때까지 남겨 둔다.

## 원본과 실행 이력

공식 결과는 `checkpoints/active/template_morphology/20261130T164013Z/`의 세 `.pt`, `_validation/`, `_alignment/`, `comparison.csv`, `per_class.csv`, `paired_deltas.csv`, `alignment.csv`다. 전체 pipeline 종료 코드는 0이다.

첫 시도 `20261130T162559Z`는 새 진입점의 thread 제한 누락으로 36 threads를 사용해 최종 protocol 검증에서 중단됐다. 이를 발견한 뒤 진입점을 수정하고 같은 세 조건을 **새 폴더에서 전부 재실행**했다. 원본 메타데이터는 고치지 않았다. 첫 시도의 로그·메타데이터는 `outputs/_maintenance/vast_template_thread_mismatch/20261130T162559Z_metadata.tar.gz`, 전체 원본은 서버의 해당 실행 폴더에 보존하며 공식 비교에는 넣지 않는다. 수정한 실행의 AUROC/AP/Fmax는 첫 시도와 같았지만, 보고에는 지정 조건을 충족한 새 실행만 쓴다.

## 재검증

```powershell
python ecg/beat/audit_study.py --study template --checkpoint-dir checkpoints/active/template_morphology/20261130T164013Z
```

52개 결과 파일을 원격 원본의 파일 목록·SHA-256과 대조해 모두 일치함을 확인했다. 저장 weight로 fold 9 전부를 로컬 CPU replay한 최대 확률 오차는 control 5.25e−7, mean 5.97e−7, median 7.77e−7이었다. Run/checkpoint 메타데이터, label/ID, QRS 해시, offset별 token 수 검증도 통과했다. 상세 결과는 `outputs/active/template_morphology/20261130T164013Z/`의 `replay.json`, `robustness_paired_deltas.csv`, `audit.png`에 보관한다.

프로젝트 테스트 93개를 통과했고, 이후 압축 다운로드 변경에 대해서도 해시 불일치·덮어쓰기 방지·경로 이탈·symlink 거부 및 실제 서버 전송을 확인했다. Thread 설정을 학습 진입점에서 적용하는 회귀 테스트를 포함한다.
