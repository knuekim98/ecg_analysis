# 환자 수에 따른 학습 곡선

2026-12-01 학습 전 고정. **독립 환자가 더 늘어날 때 동일한 update 예산에서 성능이 얼마나 달라지는가?** 구조 변경과 함께 필요한 데이터/학습 병목 진단이며 새SOTA 후보를 고르는 실험이 아니다.

- Train folds1–7 환자ID를 정렬하고 독립seed2026으로 한 번 permutation한다. 앞25/50/100% 환자의 모든 labeled ECG를 포함하여 중첩 subset을 만든다. 모델seed42와 별도이며 결과를 본 뒤 환자를 다시 고르지 않는다. 모든5 superclass의 양성/음성 support를 확인하고 수·prevalence를 보고한다. Fraction은 환자 기준이며 record 비율과 다르다.
- 각 arm의 RMS는 **그 subset의 파형만**으로 적합한다. 공통 원raw mV/100Hz/QRS/beat.8초/class-attention/two-view JS1을 유지한다. Validation8 전체는 같으며9/10을 평가하지 않는다.
- DataLoader는 모든 arm에서 uniform replacement sampling으로 round당 **전체 train cohort와 같은14,955기록/117update**를 사용한다. Model·worker·samplerseed42, 같은 batch128/AdamW3e-4/wd.01, float32/TF32 off. 작은 subset도 같은update수로 비교하여 단순한step감소를 분리한다. 반복표집 때문에 작은subset은 환자당노출이 더 많다. 일반100% without-replacement 대조와 다른경로이므로 기존score를직접primary로사용하지 않는다.
- 모두고정40round=4,680update, validationBCE를 매117update마다 평가하여 best선택. Patience41로40round전에중단하지 않는다. 비교는 같은최대update와선택기회를가진data-budget experiment다. 모델의best시점update수도보고한다. Walltime/beat수/중복노출은같다는뜻이아니다.
- Primary100%−50% AUROC, 보조50−25/100−25, AP/class/Fmax/이동민감도, 환자paired bootstrap500회. 하나의중첩subset draw/학습seed만있으므로새train환자추출불확실성은포함하지않는다. 이curve에서데이터를2배확장했을때의성능을외삽하거나표현의성능상한을단정하지않는다.
- 50→100 이득이 남으면 더 많은독립정보/적절한표현학습가능성을우선한다. 작으면 현재범위에서의diminishing returns로기록하되label noise·최적화·분포차이와구분할후속근거가필요하다. 어떤경우에도평가자료를학습에추가하거나기존유망변경을누적하지않는다.

학습 전 고정 cohort 감사:

| 환자 비율 | 환자 / ECG | CD+ | HYP+ | MI+ | NORM+ | STTC+ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 25% | 3,242 / 3,748 | 852 | 475 | 963 | 1,658 | 918 |
| 50% | 6,484 / 7,480 | 1,722 | 895 | 1,904 | 3,330 | 1,836 |
| 100% | 12,969 / 14,955 | 3,415 | 1,851 | 3,841 | 6,664 | 3,672 |

```powershell
python experiments/active/data_scaling/data.py
python tools/start_vast.py --study curve
python tools/start_vast.py --action fetch
python experiments/active/data_scaling/analyze.py --checkpoint-dir checkpoints/active/data_scaling/<run-id>
```
