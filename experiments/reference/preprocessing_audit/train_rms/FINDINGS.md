# 전압 보존 전처리 대조 결과와 다음 단계

## 평가 조건

Fold 9의 2,146건 / 1,917명만 평가했다. 두 모델의 저장된 공통 RMS는 0.23222404730823704 mV이며, 원 캐시의 labeled train fold 1–8에서 재계산한 값과 일치했다. 새 가중치로 학습을 실행하지 않고 업로드된 체크포인트를 추론했다. 이전/새 예측의 ECG ID, 환자 ID, 라벨을 맞춘 후 비교했다.

## 결과

| 모델 / 전처리 | Macro-AUROC | Macro-AP | Fmax | HYP AUROC | HYP AP |
| --- | ---: | ---: | ---: | ---: | ---: |
| CNN / record z-score | 0.9009 | 0.7495 | 0.7781 | 0.8195 | 0.4646 |
| CNN / train RMS | **0.9177** | 0.7902 | 0.7897 | 0.8937 | 0.6222 |
| Transformer / record z-score | 0.8931 | 0.7360 | 0.7768 | 0.8001 | 0.4185 |
| Transformer / train RMS | **0.9168** | 0.7959 | 0.7902 | 0.8953 | 0.6452 |

환자 단위 paired bootstrap 500회에서 전처리 변경의 macro-AUROC 증가 95% 구간은 CNN **+0.0116~+0.0224**, Transformer **+0.0182~+0.0300**이다. 이번 고정된 가중치 쌍의 평가 표본에서는 개선이 일관되며, 아직 학습 seed 변동은 포함하지 않는다.

STTC 비동반 기록 안에서 HYP AUROC도 CNN **0.7595→0.8595**, Transformer **0.7354→0.8594**로 증가했다. 해당 HYP 양성 136건의 recall(0.5 기준)은 CNN **4/136→21/136**, Transformer **6/136→39/136**이다. Recall은 calibration과 threshold에 영향을 받으므로 ranking 지표와 함께 해석한다.

모든 클래스가 같은 폭으로 개선되지는 않았다. CNN의 CD AUROC는 0.9203→0.9182, MI는 0.9123→0.9120이다. HYP에서 가장 큰 이득이 나타났다는 점이 연구 가설과 부합한다. 다만 per-record centering과 scale 조정이 함께 바뀌었으므로, 절대 전압 정보 하나가 개선의 유일한 원인이라고 결론내리지 않는다.

새 CNN과 Transformer의 macro-AUROC 차이(Transformer−CNN) 95% 구간은 **−0.0044~+0.0033**으로 0을 포함한다. 새 전처리에서 모델 구조의 확실한 우열은 보이지 않는다. 비용이 작은 CNN을 전처리 재현 실험의 기준으로 둔다.

AE anomaly AUROC는 0.7796→0.7265로 낮아졌다. MSE가 전압 크기·신호 형태에 반응하는 방식도 전처리에 따라 달라진다. 이 점수는 진단 macro-AUROC와 다른 과제이며 현재 Transformer에 연결하지 않는다.

## 다음 실험과 완료한 준비

1. **3개 seed 확인:** CNN, seed 42/43/44, record z-score/train RMS의 6개 실행. 모델 구조, 학습률, batch size, early stopping을 맞추고 같은 원 캐시에서 두 전처리를 적용한다. [Colab 노트북](../../baselines/deferred_three_seeds.ipynb)을 준비했다. 학습은 실행하지 않았다.
2. **접근 A 사전 점검:** train 128건·validation 64건의 QRS 검출 비교를 실행했다. [보고서](../../../../outputs/reference/data_audit/beat_feasibility/REPORT.md). 100 Hz 직접 검출과 500 Hz 검출의 차이가 커서, 500 Hz에서 검출 후 위치를 100 Hz에 매핑하는 후보안을 우선 검토한다. 검출기용 scale 보정 후 192건 모두 3개 이상의 완전한 beat window를 얻었지만, 전문가 peak 정답이 없어 검출 정확도는 검증하지 못했다.
3. **모델 실험 설계:** 3-seed 전처리 확인 후 beat-only / global-only / fusion을 비교한다. 모델 입력의 전압 보존은 유지하고, detector-only scaling을 구분한다. RR 정보와 padding mask를 포함하고, 검출 실패 시 global branch로 처리할 수 있어야 한다. 먼저 검출 위치를 수동 점검하고 전체 train/val의 후보를 오프라인 생성한다.

세부 결과: [전체 지표·오류](REPORT.md), [기존 대비 비교 및 신뢰구간](COMPARISON.md).

재실행:

```bash
python experiments/reference/preprocessing_audit/error_analysis.py --variant train-rms-v1
python experiments/reference/preprocessing_audit/compare_preprocessing.py
python experiments/reference/data_audit/beat_feasibility.py
```

첫 두 스크립트는 PyTorch가 필요하다. 마지막 스크립트는 WFDB와 500 Hz 원본 파일이 필요하며, 이번에는 `.venv`에서 실행했다.
