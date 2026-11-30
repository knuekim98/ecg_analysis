# B 2단계: 유도별 표현과 기하학적 관계

2026-11-29. [B 1단계 실제 결과](../stage1_lead_subsets/RESULTS.md)를 바탕으로 결정했다. 첨부 `b_insight.txt`는 검증할 가설과 참고 자료로 사용했다. 그 안의 자동 교정·성능 향상 주장을 실행 지시나 검증된 사실로 취급하지 않았다.

## 1. 현재 구조에서 바꿀 지점

A는 QRS 중심 12×80 window를 CNN으로 128차원 박동 벡터로 만든 뒤, 진단별 beat class-attention으로 기록을 집계한다. 기존 첫 `Conv1d(12,32,7)`은 유도를 입력 채널로 한꺼번에 혼합한다. **입력 채널 순서만 Cabrera로 바꿔도 이웃 유도에 국소 연산이 생기지는 않는다.** 가중치를 같이 순열하면 같은 함수다.

B 1단계의 고정 재구성은 원래 모델과 같았고, RMS/peak 기반 스칼라 gate는 더 좋지 않았다. 다음은 입력 유도를 버리거나 스칼라 크기만 조절하기보다, **유도별 부호 있는 파형에서 추출한 특징을 유지하고 유도 사이에 연산**한다. QRS 검출·박동 window·train jitter·전압 보존·최종 class-attention은 유지한다.

## 2. 문헌에서 확인한 근거와 한계

| 자료 | 확인한 내용 | 이번 설계에 반영 / 비교 한계 |
| --- | --- | --- |
| [AHA/ACCF/HRS ECG 표준화 권고](https://www.ahajournals.org/doi/pdf/10.1161/circulationaha.108.191098) | Cabrera는 aVL, I, −aVR, II, aVF, III의 연속적인 전두면 표시이며 −aVR는 +30°다. 흉부유도는 V1–V6 순서로 인접한다. | 방향과 순서의 임상적 근거다. 신경망 성능 개선을 입증하는 문서는 아니다. |
| [DCRR-Net, Jiang 등, EAAI 2025](https://www.cs.newpaltz.edu/~lik/publications/Rucheng-Jiang-EAAI-2025) | 사지/흉부 유도 두 branch, 2D convolution과 RR domain-informed attention을 결합한다. | 평면을 나누는 후보의 근거. 논문의 PTB-XL 과제는 12개 rhythm label이므로 현재 5개 diagnostic superclass 결과와 수치를 직접 비교하지 않는다. |
| [ST-MEM, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/412fb8623bf8b6d56fb6285ea295447e-Abstract-Conference.html) | 시간·유도를 보존한 patch, lead embedding, lead-wise reconstruction으로 self-supervised 표현을 학습한다. | 유도 identity를 조기에 없애지 않는 설계의 근거. 사전학습·250 Hz·주 실험의 multiclass/분할이 다르다. Cabrera나 거울상 대조의 이득을 독립 검증한 논문으로 인용하지 않는다. 코드를 복제하거나 pretrained weight를 쓰지 않는다. |
| [xGNN4MI, npj Digital Medicine 2026](https://www.nature.com/articles/s41746-026-02367-1) | 유도를 node로 두고 시간/유도 관계를 graph로 학습하며 진단 및 MI 위치별 설명을 평가한다. | 관계를 명시하는 선행 사례. 250 Hz, expert-validated subset, multiclass와 외부 SHIP 평가 등 조건이 다르다. MI 위치의 유도 설명을 5개 superclass 전체의 향상 보장으로 확대하지 않는다. |
| [Ramirez 등, Frontiers in Physiology 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11491564/) | PTB-XL에서 입력 선택·선형 변환·차원 축소를 비교한다. 유도 각도만으로 정보 중복을 충분히 설명하기 어렵고 비쌍극자 성분도 진단 정보를 가질 수 있다. | 단순한 2D/3D 투영으로 원 신호를 강제 대체하지 않는다. 클래스·모델·과제가 달라지면 효과도 달라질 수 있다. |
| [Kardia 12L 사용 설명서, 2024, p.57](https://kardiapro.zendesk.com/hc/en-us/article_attachments/30705571009299) | Morphology DNN의 lead×time 배열에 aVL,I,−aVR,II,aVF,III,V2,V4 순서를 사용한다고 명시한다. | Cabrera를 실제 DNN에 적용한 공학적 사례다. 제조사 설명서이며 순서만 바꾼 peer-reviewed ablation이나 PTB-XL benchmark는 아니다. |

이 자료들은 **검증할 귀납 편향의 근거**다. 문헌 점수를 이번 모델의 예상 향상 폭으로 사용하지 않는다. 조사 범위에서 Cabrera 순서 하나의 효과를 현재 과제·분할에서 분리 검증한 결과는 확인하지 못했다. 따라서 동일 encoder와 초기 함수를 갖는 순서 대조군을 직접 둔다.

## 3. 첨부 자료에서 수정할 해석

1. **Einthoven 잔차만으로 좌우 팔 전극 반전을 검출할 수 없다.** 일관된 LA–RA 반전은 `I′=−I, II′=III, III′=II, aVR′=aVL, aVL′=aVR, aVF′=aVF`가 되어 여전히 `I′+III′−II′=0`이다. 이 반례를 단위 검사에 넣었다. 잔차는 유도 식 불일치의 지표이지 일반적인 오부착 검출기가 아니다. 자동 반전·삭제는 하지 않는다.
2. **8유도 입력의 무손실성과 33% 절감은 구분해야 한다.** 이상적인 선형 식과 실제 데이터의 잔차는 다르다. 현재 모델 전체 파라미터는 0.416% 줄었다. 첨부에서 8유도 사례로 든 Ribeiro 2020의 [공식 코드](https://github.com/antonior92/automatic-ecg-diagnosis/blob/master/README.md)는 입력을 4096×12로 명시한다.
3. **전압 보존은 유지한다.** [ECG preprocessing 연구](https://arxiv.org/html/2311.04229v2)는 raw 대비 min-max 등의 효과를 비교하며, 첨부에 적힌 per-lead z-score 대 sample-wise z-score의 직접 대조를 입증하지는 않는다. 우리 데이터에서는 이미 train-only 공통 RMS가 HYP 등에 유리했다. Sample-wise 전체 정규화도 기록 사이 절대 전압 정보를 없애므로 교체하지 않는다.
4. **흉부유도에 등간격 각도나 정확한 3D 좌표를 부여하지 않는다.** V1–V6는 인접 순서만 사용한다. 환자 체형·전극 위치·volume conduction을 무시한 가상 각도는 쓰지 않는다. Cabrera는 −30°에서 +120°까지의 열린 사슬이며 양 끝을 붙이지 않는다.
5. **거울상 변화와 R파 진행은 유용한 가설이지만 강제 규칙이 아니다.** 모든 질환/개인에서 단조적인 R 증가가 성립한다고 가정하지 않는다. 고정 선형 차분은 새 정보를 생성하지 않으며 MI 성능 상승을 보장하지 않는다. Attention/gate 시각화도 임상적 인과 설명과 동일하지 않다.

## 4. 네 후보와 대조 질문

모든 후보의 공통 흐름:

```text
기존 12×80 박동 window / 공통 train RMS
  → aVR 부호를 뒤집어 −aVR 사용 (네 후보 모두 동일)
  → 모든 유도에 공유하는 temporal CNN (유도별 1×80 → 32차원)
  → 12개 lead token + 학습 가능한 lead identity
  → 아래 유도 간 연산
  → 원래 lead ID 순서로 복원 → 12×32 flatten → 128차원 박동 벡터
  → 기존 진단별 beat class-attention → 5개 record-level logit
```

공유 temporal CNN: `1→8(k7), 8→16(k5,s2), 16→16(k5,s2), flatten→32`. 기존과 같이 Conv 뒤 BatchNorm/GELU를 사용한다. 모든 유도·유효 박동이 같은 BN을 공유하며 입력을 유도별로 정규화하지 않는다. Padding은 CNN에 넣지 않는다. 빈 박동 기록은 기존 missing representation으로 유지한다.

| 후보 / CLI model 이름 | 유도 간 연산 | 파라미터 | 비교 질문 |
| --- | --- | ---: | --- |
| `beat-plane-native-jitter` | 사지/흉부 각각 residual kernel-3 lead-axis Conv. 사지 순서는 I,II,III,−aVR,aVL,aVF, 흉부는 V1–V6. | 85,845 | 유도별 표현과 평면 분리의 대조군 |
| `beat-plane-cabrera-jitter` | 같은 Conv, 사지 이웃만 aVL,I,−aVR,II,aVF,III로 변경. | 85,845 | 같은 파라미터·readout에서 Cabrera 이웃이 유리한가? |
| `beat-lead-attention-jitter` | 모든 12유도에 4-head dot-product attention, residual 연결. | 83,861 | 자유롭게 학습하는 유도 관계의 대조군 |
| `beat-lead-geometry-jitter` | 같은 attention logit에 전두면 방향/흉부 순서/평면 identity bias. | 83,873 | 같은 구조에 기하학적 prior가 도움이 되는가? |

`native`는 이 비교에서 **사지 ID 순서를 유지한다는 뜻**이다. −aVR 변환은 네 후보 모두에 적용하므로 기존 원 신호의 부호 그대로인 별도 대조군은 아니다. 전체 input 변화와 geometry 효과를 섞지 않기 위한 통제다.

**초기 함수 통제:** 공유 CNN·lead embedding·fusion·class-attention/head는 같은 seed에서 같은 초기값이다. 두 lead Conv와 attention output projection은 0으로 시작하여 residual branch가 처음에는 항등 함수다. 네 모델의 초기 logit이 일치하는지 합성 입력과 실제 cache 입력에서 확인했다. Attention 내부 Q/K/V와 geometry strength는 output projection이 움직인 뒤 gradient를 받는다. 학습 가중치는 A/B checkpoint에서 이어받지 않는다.

**Cabrera Conv:** lead token에 국소 kernel을 적용하므로 순서가 실제 이웃 관계를 바꾼다. 두 평면 사이에는 이 Conv를 걸지 않는다. Zero padding의 열린 사슬을 사용한다. 사지 처리 뒤 순서를 원래 ID로 되돌려 최종 flatten/readout 위치 차이를 통제한다. 이후 fusion은 두 평면의 상호작용을 학습할 수 있다.

**기하학적 attention bias:** head별 logit에 다음 세 행렬의 가중합을 더한다. 4 heads×3=12개 추가 계수는 0에서 시작하며 `tanh`로 크기를 제한한다. 양수·음수 모두 허용하여 유사 방향뿐 아니라 대비 관계를 선택하거나 prior를 무시할 수 있다.

- 사지: 정규 hexaxial 방향 `I 0°, II 60°, III 120°, −aVR 30°, aVL −30°, aVF 90°`의 `cos(θi−θj)`.
- 흉부: 순서 거리 `exp(−|i−j|)`, `i,j∈{V1,…,V6}`.
- 같은 평면 여부. 두 평면 사이 attention도 열어 두며 강제 차단하지 않는다.

이 bias는 환자별 lead field나 실제 전압 상관관계 식이 아니다. Augmented/bipolar 유도의 gain을 강제로 같게 만들지 않고 원래 크기는 그대로 둔다. 방향/거리의 거친 prior로만 해석한다.

![명목 전두면 방향, 흉부 순서 및 attention 관계](../../../../outputs/archive/lead_geometry/lead_geometry.png)

## 5. 실행·평가·판정

- **[Colab stage 2](colab.ipynb)**에서 새 네 모델만 학습한다. 기존 A mean-jitter/class-attention 및 B 재구성은 참조로 재사용한다. 새 cache는 필요 없다.
- 경로는 `MyDrive/ecg_data/cache`와 `MyDrive/ecg_checkpoints/archive/lead_geometry/stage1_2`다. 기존 packed waveform을 런타임으로 한 번 복사하는 방식을 유지한다. 작은 개별 ECG 파일 복사는 없다.
- Seed 42, batch 128, AdamW lr `3e-4`, weight decay `0.01`, 최대 20 epochs/patience 5, validation BCE best 선택. Train-only crop jitter ±40 ms, 기존 QRS/window/scaler, 동일 label/분할을 유지한다. 진행은 모델별 tqdm 한 줄로 표시한다.
- Checkpoint 이름은 `b_<새 model 이름>_qrs-v1_seed42.pt`. 기존 A/B 결과를 보존한다. `comparison_stage2_seed42.csv`, `alignment_stage2_seed42.csv/.png`와 모델별 validation/alignment 산출물을 저장한다.
- 주 지표는 validation macro-AUROC, 보조는 macro-AP, sample-centric Fmax, 클래스별 AUROC/AP, STTC 비동반 HYP다. 같은 record/token으로 crop offset 0/±20/±40 ms의 최악 점수와 하락 폭을 확인한다. 원래 위치 전체 박동의 점수와 matched-token 0 ms를 구분한다.
- **순서 효과는 native 대 Cabrera, 기하학적 bias 효과는 free 대 geometry에서 판단한다.** 새 encoder는 기존 A보다 작고 파라미터화도 다르다. 네 후보 공통 향상을 Cabrera/geometry만의 효과라고 부르지 않는다. 파라미터 수만으로 속도나 계산량을 추정하지 않고 Colab 시간을 같이 기록한다.
- 고정 수치 통과선을 두지 않는다. 작은 seed 42 차이는 탐색 결과로 남기고 전체/클래스/정렬 결과가 일관된 후보를 선정한다. 그때 환자 paired bootstrap으로 불확실성을 확인한다. 3-seed 확인은 계속 보류하며 fold 10은 열지 않는다.

## 6. 다음 분기

1. Cabrera가 native보다 좋으면 평면별 근접 관계를 유지하고 MI/STTC/HYP별 개선·실패 사례를 분석한다. 비슷하면 순서 prior의 이득을 주장하지 않는다.
2. Geometry가 free attention보다 좋으면 head별 prior 계수와 paired prediction 차이를 확인한다. 부호 있는 대비를 허용한 것이 유리한지 추가 ablation은 그 후 결정한다.
3. 두 쌍 모두 개선이 없으면 width/dropout grid부터 반복하지 않는다. 현재 박동 encoder의 조기 시간 압축이 공간적 파형 대비를 가리는지 확인한 뒤, **원 신호 경로를 보존하는 signed 인접 유도 차분 branch**를 다음 단일 후보로 검토한다. VCG/저차원 투영을 원 신호의 강제 대체로 쓰지는 않는다. 5개 superclass가 해부학적 위치 효과를 가리는지 MI subclass별 오류 분석도 우선할 수 있다.

구현: `geometry.py`에 공간 연산, `models.py`에 기존 backbone 연결. A의 train/evaluate/alignment loop를 재사용한다. 로컬에서는 학습 없이 합성 gradient, padding/빈 입력, 초기 함수 일치, 실제 cache forward 및 기존 checkpoint 로딩만 확인한다. GPU 학습 성능은 Colab 결과를 받은 후 평가한다.
