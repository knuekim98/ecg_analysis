# 입력 문맥과 하위 진단 오류 감사 결과

## 실행과 검증 범위

Stage4 분석 후 B의 구조 미세 조정을 종료하고 실제 입력·오류를 점검했다. Fold 9의 2,146개 기록 전체에 [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/)의 ECGDeli global 자동 fiducial을 내려받아 비교했다. 주석 총량은 5,469,272 bytes로 약 5.47 MB다. 전문가 ground truth가 아니며 annotation의 정확성을 임상 정답으로 간주하지 않는다.

기존 24,483개 완전한 QRS token 중 24,293개(99.224%)가 ±100 ms 안에서 ECGDeli R과 일대일로 연결됐다. 모든 기록에 매칭이 있었고 차이의 중앙값은 4 ms, 95백분위는 20 ms였다. 이는 자동 검출기 간 일치도이며 민감도/정밀도 측정이 아니다. 사용한 QRS cache SHA256은 기존 학습과 같다. 모델 재학습이나 새 입력으로의 성능 평가는 하지 않았다.

P의 완전한 onset/peak/offset 조합은 2,122개 기록의 22,963개 매칭 박동에서 확보했다. 주석이 없거나 불완전한 구간은 unknown으로 남겼다. 아래 비율의 분모는 해당 파형의 유효한 자동 주석이다. 1AVB 80건, IVCD 78건 모두 P 구간이 하나 이상 있었으며 집단은 다른 진단과 겹칠 수 있다.

## 1. 실제 시간 영역의 누락은 있다

현재 window는 `R−300 .. R+500 ms`다. **박동을 합친 비율**은 다음과 같다.

| 집단 | 자기 token에 P 전체 포함 | 모든 token의 union에 P 전체 포함 |
| --- | ---: | ---: |
| 전체 | 97.37% | 98.08% |
| CD | 94.13% | 95.52% |
| 1AVB | 84.55% | 89.25% |
| IVCD | 93.25% | 93.70% |

1AVB에서는 P 구간의 약 15.45%가 자기 token에 온전히 들어오지 않고, 약 10.75%는 모든 token을 합쳐도 일부가 빠진다. 같은 원래 token을 유지한 채 앞을 200 ms 늘린 가상 window `[-500,+500] ms`는 이 집단의 관측 P를 모두 포함했다. 이는 포함률 비교이며 학습 성능 개선을 뜻하지 않는다.

전체 T 구간의 union 포함률은 95.96%, STTC에서는 93.78%였다. 뒤를 늘린 `[-300,+700] ms`에서는 각각 99.85%/99.70%였다. 반면 유효한 QRS 구간은 현재 자기 token에 100% 포함됐다. 이 조건에서 QRS 검출기를 먼저 교체할 근거는 약하다.

빠른 맥박 기록의 비중을 줄인 **기록별 비율 평균**도 계산했다. 현재 P same/union은 전체 97.11%/97.76%, 1AVB 81.87%/86.36%, IVCD 91.70%/92.13%였다. `coverage.csv`에 박동 기준과 기록 기준을 모두 남겼다. Clip된 가상 window는 같은 원래 token을 유지하므로 긴 문맥이 기록 밖으로 나가면 관측 가능한 10초 안에서만 계산했다.

## 2. 누락만으로 어려운 오류를 설명할 수는 없다

관측된 P가 전부 자기 token에 포함된 1AVB 기록 45건의 A CD BCE 평균은 **1.0256**, 일부가 밖에 있는 35건은 **0.6052**였다. IVCD에서는 각각 64건/1.6861, 14건/0.5706이었다. 누락 집단이 더 어려운 단순한 관계는 관찰되지 않았다. 집단 크기·동시 진단 등이 달라 인과 비교는 아니다.

고오류 예시 ECG 16209(1AVB), 8233(IVCD)에서도 관측 P가 자기 window 안에 있었다. `context_examples.png`에 낮은/높은 A CD score 예시를 정해진 규칙으로 뽑고 원 신호와 자동 global marks를 그렸다. 이는 대표 표본이나 수동 재진단이 아니다.

기존 전체 10초 global CNN도 같은 CD score 하위군 ranking에서 1AVB **0.8767**, IVCD **0.7828**로 A class-attention의 **0.9201/0.8247**보다 낮았다. 모델 용량과 구조가 달라 window의 인과 대조군은 아니지만, 전체 문맥을 주기만 하면 문제가 해결된다는 주장을 지지하지는 않는다.

## 3. 더 분명한 패턴: 다른 CD 코드가 없는 기록이 어렵다

| 집단 | 같은 기록의 다른 CD 코드 | n | A CD score 중앙값 | 양성 CD BCE 평균 |
| --- | --- | ---: | ---: | ---: |
| 1AVB | 없음 | 46 | 0.2796 | 1.3831 |
| 1AVB | 있음 | 34 | 0.9921 | 0.1092 |
| IVCD | 없음 | 65 | 0.1929 | 1.7112 |
| IVCD | 있음 | 13 | 0.9051 | 0.3589 |

`다른 코드 없음`은 **CD 내부에서만**의 구분으로 MI/HYP/STTC 동반이 없다는 뜻이 아니다. 다른 CD 코드 수는 공식 superclass와 같은 code-presence 규칙을 사용했다. 분석 대상 1AVB는 likelihood>0인 80건(100:77건, 50:3건), IVCD는 모두100인 78건이다. 자동 fiducial과 사람 label이 다르게 보이더라도 label을 수정하거나 기록을 제거하지 않았다. 낮은 신뢰도 label만으로 이번 오류를 설명할 근거도 부족하다.

이 결과는 coarse CD만 학습할 때 드문 하위 표현이 충분히 구분되지 않았을 가능성을 제시한다. 다른 동시 소견의 난이도 차이 등 대안 설명이 있으므로 supervision 가설을 직접 대조해야 한다.

## 4. 결정과 준비한 후속 실험

**주 방향은 23개 diagnostic subclass의 보조 supervision으로 정했다.** 입력·window·A encoder·beat attention은 그대로 두고, 해당 parent의 pooled feature에 작은 subclass head만 추가한다. 동일 용량에서 auxiliary loss 0 대 0.3을 비교한다. [구현·Colab 실행·평가 규칙](../hierarchy/README.md).

현재 파일에서 diagnostic code 44개와 subclass 23개를 확인하고, fold 1–8/9의 표본 수와 parent 관계를 점검했다. 예: `_AVB` 658/83, IVCD 630/78, LVH 1,708/210이다. PMI 13/2, SEHYP 24/3처럼 희소한 subclass도 있어 보조 점수 해석에는 support를 붙인다. 새 cache는 만들지 않고 기존 metadata에서 train target을 구성한다.

선행 사례로 [Wang & Hauskrecht, AIME 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10256236/)는 PTB-XL의 5+23 계층 의존성을 CTBN으로 모델링했고, [Multi-task ECG/CoT 연구](https://www.mdpi.com/2227-9032/11/7/1000)는 클래스 분할/병합 보조 과제를 비교했다. 이번의 작은 보조 head는 이들 모델의 재현이 아니며 문헌 점수를 직접 비교하지 않는다.

Window 확장은 보조 가설로 남긴다. 진행한다면 같은 encoder 크기·R 위치·token 수를 갖는 padded control에서 앞/뒤 문맥만 채우는 대조가 필요하다. 누락률을 성능 향상으로 바꿔 해석하거나, 구조·문맥·loss를 동시에 바꾸지 않는다.

실행 산출물은 `research/context_windows/`의 상태/기록/박동/포함률/주석 provenance, CD 하위군 점수, 동시 진단 오류, 기록별 interval 및 예시 그림이다. 원본 checkpoint와 raw/QRS cache는 유지했고 fold 10은 평가하지 않았다. 3-seed 확인은 계속 보류한다.
