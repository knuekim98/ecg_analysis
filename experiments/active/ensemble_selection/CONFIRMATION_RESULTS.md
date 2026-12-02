# Fold9 확인과 최종 recipe 고정

2026-12-02. [OOF 결정](OOF_DECISION.json)을 `516f1f4`로 커밋·push한 뒤 fold9를 열었다. [사전 확인 순서](README.md)에 따라 **EMA / CNN–BiGRU / grid의 동일가중 확률 평균**을 최종 recipe로 선택했다. 같은 seed 안에서 세 계열을 평균하고, seeds42/43/44의 결과를 다시 평균한다. [FINAL_RECIPE.json](FINAL_RECIPE.json)에 구성·epoch·threshold·전처리의 출처를 고정했다.

## 확인 결과

이번 고정 epoch로 folds1–8을 학습한 모델의 fold9 결과다. 표의 AUROC/AP는3-seed의 **예측을 평균한 뒤** 계산했다. 2,146 ECG / 1,917 환자를 사용했다.

| 구성 | Forward 수 | Macro-AUROC | Macro-AP | 고정 threshold micro-F1 | 고정 threshold macro-F1 | 설명용 Fmax |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EMA 3-seed | 3 | .935732 | .830341 | .787662 | .759779 | .820073 |
| **세 계열 동일가중 3-seed** | **9** | **.936901** | **.832977** | **.791617** | **.763773** | **.821964** |
| 네 계열 class convex 3-seed | 12 | .937562 | .833917 | .792117 | .765643 | .822238 |

기본 후보는 EMA 대비 AUROC +.001168 / AP +.002635다. 평균 AUROC가 비음수, AP 손실≤.001, 모든 class AUROC 손실≤.003인 사전 기준을 통과했다. 네 계열 가중 평균이 추가로 AUROC .000661 높지만, 확인 단계는 최고 점수 재선택이 아닌 **기본 → 최고 OOF → EMA의 고정 순서**다. OOF에서 충분히 가까운 성능과 적은 계열·단순 결합을 이유로 선택한 기본 후보를 유지한다. Fold9에 맞춰 가중치나 규칙을 바꾸지 않았다.

기본 후보의 EMA 대비 class AUROC 차이는 CD +.000656, HYP +.002436, MI −.000116, NORM +.002014, STTC +.000852다. **STTC AP는 −.005479**이므로 모든 지표·class의 일률적 개선으로 표현하지 않는다. [전체 class 지표](tables/confirmation_metrics.csv)

각 seed 내3계열 평균은 같은 seed의 EMA보다 AUROC/AP 모두3/3 양수였다. 이는 단일 seed 모델 대비 비교이며 위9-forward 대3-forward 앙상블 비교와 다르다. 환자 불확실성·비용을 맞춘 비교·subgroup·합성 스트레스 분석은 별도 집계에서 보고한다. [seed별 수치](tables/confirmation_seeds.csv), [조건별 수치](tables/confirmation_conditions.csv)

F1의 class별 threshold는 OOF1–8에서 고정했으며 fold9로 재조정하지 않았다. Fmax는 이 평가 자료에서 단일 threshold를 최대로 잡은 sample-centric 설명 지표이므로 고정 threshold micro/macro-F1과 구별한다.

## 재현 및 최종 학습과의 구분

15개 확인용 checkpoint의 SHA·학습/평가 ID·train-only RMS·QRS·고정 epoch·class 순서·seed 초기화를 검사했다. 전체 clean CPU 재추론의 GPU 확률 대비 최대 절대 오차는 **3.36532e−6**으로2e−5 기준을 통과했다. [감사 기록](tables/confirmation_audit.json). 학습 source는 `3b8796a0a9650f86053ae53a11d56a274dd76999`, 확인 source는 `e3e28fb1bbdf9a33983d743d0fde74d090817e3b`다.

선택 후 동일 결합 알고리즘과 threshold 적합 절차를 OOF1–9의19,230 ECG /16,740 환자에 적용했다. OOF1–8 행은7개 fold를 학습한 base 모델, fold9 행은8개 fold를 학습한 seed42 모델에서 왔다. 이를 새로운 hyperparameter 탐색에 사용하지 않았다. 최종 threshold는 [FINAL_RECIPE.json](FINAL_RECIPE.json)의 값이며, 위 표는 재적합 전 OOF1–8 threshold를 사용한 확인 결과다.

다음 단계는 고정된 세 계열×3seed의9개 학습 궤적을 folds1–9 전체에서 실행하고, EMA 궤적의18epoch A 참고도 함께 보존하는 것이다. **새 all1–9 weights에는 위 fold9 성능을 붙이지 않는다.** 최종 가중치의 출처·추론 재현과 실제 비용은 학습·회수 후 별도로 확인한다. 이 문서는 recipe 결정의 기록이며 최종 bundle 검증 완료를 뜻하지 않는다.

Fold9는 과거 연구 이력이 있고 이번 최종 후보 결정에도 사용했으므로 blind test가 아니다. 이번 단계에서 fold10은 학습·선택·평가에 사용하지 않았다. 통계 구간은 고정 모델 조건의 환자 불확실성과 seed 변동을 구분해 해석하며, 반복 선택 편향을 제거했다고 주장하지 않는다.
