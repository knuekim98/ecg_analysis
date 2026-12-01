# 최종 recipe와 ensemble 선정

2026-12-01 사용자 승인: folds1–9를 개발에 사용하고 최종 후보를 확정한다. Factorial 조합은 하지 않는다. Test10은 학습·가중치·threshold·선택·평가에 사용하지 않는다. 직전의250 Hz×EMA 조합 계획은 이번 범위에서 제외하고 **이미 확정한 단독 모델의 결합**을 평가한다.

## 순서와 완료 조건

1. 검증된fold8 단독 예측에서 동일 구조 seed 평균, 이질적 평균, 확률/로그오즈 평균, 제한된 가중치와 class별 regularized stacking을 비교한다. 예비 네 모델도 저비용의 예측 분석에 포함한다. 이미 base checkpoint 선택에 사용한fold8이므로 여기의 meta cross-validation도 독립 검증으로 부르지 않는다.
2. EMA/BiGRU와 최대2개 추가 계열로 좁힌다. 추가 계열은3-seed 평균 예측의 EMA와1:1 확률 평균에서 EMA3-seed 대비 AUROC .0005 이상 및 AP 비음수인 것을 우선하고, 같은 조건에서 상위 AUROC 순으로 선택한다. 탈락은 모든 ensemble 가중치에서 무효라는 뜻이 아니다. 실제 결과와 선택 이유를 기록한다.
3. Folds1–8에서 patient-disjoint **8-fold OOF** 예측을 만든다. 각holdout fold를 뺀7개fold로 학습하며 holdout label을 epoch/정규화에 사용하지 않는다. 학습epoch은 이전 독립 실험의 best-epoch 중앙값으로 사전 고정한다. 한 seed42의 각계열 OOF 모델을 만들고, 가중치학습·단순평균·regularized stacking의 비교와 가중치 안정성을 OOF에서 평가한다. 모델/방법 선택은fold9를 보기 전에 고정한다.
4. Train1–8의 고정epoch 모델을seeds42/43/44로 학습하고fold9에서 후보 결합을 확인한다. Fold9는 checkpoint 선택에도 쓰지 않는다. 실패 시 사전 지정 단순한 대안으로 축소할 수 있으나 새param grid를 열지 않는다. 보고할 fold9 성능과 이후 최종학습본을 구분한다.
5. 최종 구성/epoch/결합/threshold 규칙을 고정한 뒤 folds1–9에서 최종 모델을 학습한다. 필요하면fold9의OOF 예측도 추가하여1–9 OOF로 동일 결합 알고리즘을 재적합한다. 새weights에 fold9 성적을 붙이지 않는다. 코드·실제weights·SHA·추론 재현·분석 보고서와Git push까지 완료한다.

첫 탐색에서 고정한 계열은 EMA/BiGRU/250 Hz/detrend다. 이전3-seed best epoch의 중앙값을 실제 저장기록에서 계산해 **EMA23, BiGRU9, grid19, detrend19**로 고정했다. 원A 참고는18epoch online weights다. OOF는계열별8fit(총32), train1–8 확인용은계열별3seed(총12), 합계44개궤적이다. EMA궤적에서원A18epoch를함께저장하므로별도fit으로세지않는다. Holdout 추론은예측만저장하고fold9 점수는결합방식고정전열지않는다.

OOF는seed42의단독각계열예측으로meta-model을학습한다. 확인/최종의3-seed에서는같은meta-model을 **각seed의계열조합에먼저적용하고마지막에seed평균**한다. 먼저seed평균해더매끄러워진입력에single-seed OOF stacker를적용하는분포차이를피한다. 학습epoch은고정되며새loop에는holdout loss/early stopping이없으므로과거best-checkpoint학습과동일weights를보장하지않는다. 모든주비교는이번동일loop의예측을사용한다.

OOF의각 base 학습은 평가환자를 제외하지만 이전fold8 연구로recipe가선택되었다는 간접 영향은 남는다. Meta-validation의학습OOF row들이다른 base training fold에서 생성된 의존성도 있으므로 OOF 점수는 선택을 위한개발지표다. 분리된fold9를 추가 확인으로사용하며, 과거fold9 연구이력을 고려해완전한 blind cohort라고표현하지 않는다. Stacking은학습자료의 in-sample 예측에 적합하지 않는다([scikit-learn 공식설명](https://scikit-learn.org/stable/modules/ensemble.html#stacked-generalization)).

공식 PTB-XL의권장8/1/1 split과 all1–9최종학습은 다른조건이다([데이터설명](https://physionet.org/content/ptb-xl/1.0.3/)). 비교용train1–8weights와실용최종1–9weights를모두보존한다. 두경로를섞어문헌우위나독립test성능을주장하지않는다.

## 고정 평가와 결합 메뉴

Primary macro-AUROC, 보조macro-AP·5-class AUROC/AP·BCE/Brier·고정threshold F1·sample-centric Fmax·비용·공통 합성잡음. 원A/EMA단독 및같은구조다중seed를기준으로한다. 평균 class AUROC −.003이상 반복손실은불리한tradeoff로판정한다. 작은차이에유의성만을요구하지않되복잡한모델은효과크기와안정성을함께입증해야한다.

결합메뉴는확률동일가중, logit동일가중, 전체class공유nonnegative simplex BCE최적화, class별simplex(공유가중으로shrink), class별logit logistic stacking(L2)이다. Global/class convex ridge=.01, logistic C=.1을먼저고정한다. 민감도는ridge .001/.1 및 C .01/1의작은범위를OOF내에서만확인하며fold9에서선택하지않는다. 음수계수를허용하는stacking은특히class·오염·weight안정성을점검한다. Soft/hard gating, 고차meta-network, 모든부분집합factorial은추가하지않는다.

모든환자·ECG·class정렬/OOF학습제외/전처리fit범위를검증하고표준화와meta-fit은각학습partition에만적합한다. 원모델코드는재사용하고기존실험의split guard를완화하지않는다. 새실험은자체split builder로1–9만명시적으로허용한다. Tqdm은cache/RMS·epoch/batch·추론·bootstrap에사용한다.
