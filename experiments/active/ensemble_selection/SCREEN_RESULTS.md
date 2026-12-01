# 앙상블 예비 분석

기존 candidate-finalization의 fold8 예측을 사용했다. 아래 수치는 **3개 seed의 확률을 평균한 뒤 평가한 성능**이며, 이전 보고서의 seed별 성능 평균과 다르다. Base checkpoint가 이미 fold8에서 선택되었으므로 meta cross-validation을 하더라도 이 분석은 개발 단계의 탐색이다.

| 구성 | Macro-AUROC | Macro-AP | ECG당 모델 forward 수 |
| --- | ---: | ---: | ---: |
| EMA 3-seed | .947364 | .865866 | 3 |
| 250 Hz grid 3-seed | .947903 | .866746 | 3 |
| EMA + grid 동일 확률 평균 | .948458 | .868170 | 6 |
| EMA + detrend 동일 확률 평균 | .947960 | .867057 | 6 |
| EMA + BiGRU 동일 확률 평균 | .947820 | .866427 | 6 |
| 7계열 동일 확률 평균 | .948851 | .868882 | 21 |
| 7계열 공유 convex 가중치, meta-CF | .949019 | .869043 | 21 |
| 7계열 class별 convex 가중치, meta-CF | .948920 | .869041 | 21 |
| 7계열 class별 logit stacking, meta-CF | .948449 | .867524 | 21 |
| 7계열 cross-class stacking, meta-CF | .948085 | .867344 | 21 |

7계열은 EMA, grid, BiGRU, detrend, GELU, noise, wander다. 원 A는 EMA와의 중복 때문에 7계열 결합에서 제외하되 쌍 비교에는 포함했다. Meta-CF는 환자별 5-fold로 meta-fit과 threshold를 분리한다.

서로 다른 구조라고 자동으로 좋은 앙상블이 되는 것은 아니다. 동일한 2-forward 비용에서, 서로 다른 seed의 EMA 두 개와 `EMA + 다른 계열`을 비교한 평균 AUROC 차이는 grid +.000116, BiGRU −.001011, detrend −.001131이었다. 각 비교는 seed42→43→44→42의 순환 쌍을 사용하며, 같은 모델을 공유하므로 세 개의 독립 실험으로 취급하지 않는다. 반면 EMA 한 개와 비교하면 세 계열 모두 개선했다. 구조 다양성과 seed 평균의 이득을 구분할 필요가 있다.

고정 모델에 조건부인 1,000회 paired-patient bootstrap에서도 같은 비용의 우위는 제한적이었다. Grid의 ΔAUROC 95% 구간은 [−.000589,+.000793], ΔAP [−.001307,+.001885]로0을 포함했다. BiGRU의 ΔAP는 −.002854 [−.005268,−.000219], detrend의 ΔAUROC는 −.001131 [−.001871,−.000414]였다. 반면 비용이3→6forward로 늘어나는 EMA+grid 대 EMA3 비교는 ΔAUROC +.001093 [.000386,.001805], ΔAP +.002304 [.000613,.003964]였다. 추가 모델의 이득은 있으나 같은 비용의 구조 다양성 효과와 같지 않다. [구간 표](tables/screen_bootstrap.csv)는 탐색용이며 checkpoint/family 선택 및 학습 seed의 불확실성을 제거하지 않는다. 이 구간으로 이미 고정한 후보나 선택 규칙을 바꾸지 않았다.

21-forward의 7계열 동일 평균은 6-forward의 EMA+grid보다 AUROC가 .000393 높다. 공유 convex 가중치는 7계열 동일 평균보다 .000168 높았고, stacking의 우위는 없었다. 따라서 작은 점수 차이만으로 복잡한 결합을 채택하지 않고, OOF에서 상보성·가중치 안정성·class별 손실·비용을 확인한다.

사전 추가 계열 규칙은 EMA/BiGRU를 유지하고, EMA 3-seed와의 동일 확률 평균이 EMA 단독보다 AUROC .0005 이상 높고 AP가 감소하지 않는 계열 중 최대 두 개를 선택하는 것이다. 이 규칙으로 **EMA, BiGRU, grid, detrend**를 OOF 대상으로 고정했다. 이는 나머지 계열이 모든 결합에서 쓸모없다는 결론은 아니다.

이전 3-seed best epoch의 중앙값으로 EMA23, BiGRU9, grid19, detrend19를 고정했다. 원 A 참고는 EMA 궤적의 18epoch online weights다. OOF 32회와 train1–8 확인용 12회, 총44회 학습을 실행하며 holdout loss/early stopping은 사용하지 않는다. 최종 선택 규칙은 [README](README.md), 상세 예비 수치는 [tables](tables)에 있다.

첫 원격 실행 소스의 tqdm에는 재사용한 함수의 기본 postfix 이름 `val`이 표시되지만, 전달된 loader는 training loader이고 저장 이력도 `train_loss`뿐이다. 표시 이름은 후속 소스에서 `train`으로 수정했다. 검증 loss를 계산하거나 checkpoint 선택에 사용한 것은 아니다.
