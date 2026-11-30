> **보관 실험**: 현재 후속 학습에는 채택하지 않았다. 아래는 당시 설계와 재현 기록이다. [현재 결정과 실험 장부](../../../reports/RESEARCH_SUMMARY.md)를 먼저 확인한다.

# 박동 내부 coarse temporal readout 대조

후속: [업로드 결과 분석](RESULTS.md)을 완료했다. Coarse는 전체 AUROC/AP 개선을 보이지 않아 원래 flatten 구조를 유지한다. 다음 실행은 [masked pretraining 대조/Colab](../../active/masked_pretraining/README.md)이며 아래는 완료한 readout 실험의 재현 안내다.

[Consistency 결과](../../reference/crop_consistency/RESULTS.md)에서 두 crop + JS의 이동 강건성은 좋아졌고 원래 위치 성능은 비슷했다. 다음 실험은 이 학습법을 유지하면서 박동 내부 특징을 압축하는 방식과 용량을 비교한다. 새 학습은 사용자 Colab에서 실행한다.

**[Colab에서 열기](https://colab.research.google.com/github/knuekim98/ecg_analysis/blob/main/experiments/archive/coarse_readout/colab.ipynb)** · [노트북 파일](colab.ipynb)

## 모델과 가설

공통: 12×80 입력 → 기존 Conv 3개 → 64×20 feature map → **비교할 readout** → 128차원 beat → 기존 5-class attention → CD/HYP/MI/NORM/STTC logits.

| 항목 | Control | Coarse |
| --- | --- | --- |
| 이름 | `beat-readout-control` | `beat-readout-coarse` |
| Readout | Flatten(64×20) → Linear(1280,128) → GELU | 5개 순서 있는 구간에서 mean/max → Flatten(128×5) → Linear(640,128) → GELU |
| 파라미터 | 215,461 | 133,541 (약 38% 감소) |
| Train loss | 두 view BCE 평균 + Bernoulli JS (λ=1) | 동일 |

후보의 각 bin은 convolution feature map의 연속 4개 위치다. 평균은 구간 전체 활성, 최댓값은 큰 국소 활성을 보존한다. **P/QRS/T 분절을 나타내는 bin은 아니다.** 시간 구간 순서를 유지하지만 구간 내부 위치·지속시간 정보는 감소할 수 있고, bin 경계나 convolution stride로 인한 민감도도 남는다. 개선 여부를 실험으로 확인한다.

평균 pooling으로 큰 fully connected readout을 줄이는 발상은 [Network In Network](https://arxiv.org/abs/1312.4400), 구간별 pooling으로 위치 구성을 남기는 발상은 [Spatial Pyramid Pooling](https://arxiv.org/abs/1406.4729)에서 참고했다. 두 문헌은 영상 연구다. 여기의 1차원 단일 수준 5-bin mean/max 설계는 본 프로젝트의 가설이며 원 논문의 재현이나 ECG 효과 입증이 아니다.

대조군은 직전 JS 모델과 같은 구조/학습법이다. 두 arm을 같은 Colab 환경에서 새로 학습한다. 공통 Conv/BN/attention/head 초기 가중치와 모델 생성 후 난수 상태는 동일하고, 차원이 다른 projection만 별도로 초기화한다. 전체 초기 해시와 projection을 제외한 공통 초기 해시를 저장한다. 최종 비교에서는 공통 해시 일치를 확인한다. **동일 용량 대조가 아니므로 readout과 regularization/용량 효과를 분리하지 못한다.**

## 고정 학습·평가 조건

- 공식 folds 1–8 학습 / 9 validation, 5 superclass, seed 42. 기존 raw mV + train-only RMS, QRS 캐시, 100 Hz 0.8초 window 및 모든 ECG를 유지한다.
- Batch 128개의 서로 다른 ECG. 각 기록마다 독립된 두 offset을 −4…+4 samples에서 뽑으며, 각 view 내 모든 박동·lead가 offset을 공유한다. Edge clip으로 token count를 보존한다.
- 두 view 순차 forward, BN update 두 번, 평균 BCE + 5개 독립 Bernoulli JS 평균(λ=1). Validation은 원래 위치의 한 view BCE만 사용한다.
- AdamW LR 3e-4 고정, weight decay .01, 최대 40 epoch/patience 5. 최소 원래 위치 validation BCE로 checkpoint 선택. AMP/새 scheduler/추가 loss를 함께 바꾸지 않는다.
- Colab worker 2, CPU thread 4. 실시간 tqdm/ETA와 total/BCE/JS/val/best epoch를 표시한다.
- 주 지표는 원래 위치 macro-AUROC, 보조는 macro-AP·클래스별 AUROC/AP·sample-centric Fmax·HYP/STTC 동반 여부다. Fmax는 validation 탐색값이며 micro-F1이 아니다.
- 동일-token 0/±20/±40 ms의 최악/평균 AUROC와 matched 0→최악 하락을 확인한다. Clean 악화를 작은 하락폭만으로 정당화하지 않는다. 원래 위치 차이는 환자 paired bootstrap 500회로 함께 보고한다.

Fold 10은 열지 않는다. 3-seed는 계속 보류한다. 이번에 bin 수·pooling 종류·λ를 추가 탐색하지 않는다. 원래 위치 지표와 클래스별 손실, robustness를 함께 확인하여 유지 여부를 결정하며, 작은 불확실한 차이는 우열 미확정으로 남긴다.

## 실행 및 공유

1. Colab GPU 런타임을 선택하고 모든 셀을 실행한다. 코드는 `/content/ecg_analysis`에 clone/pull한다.
2. `MyDrive/ecg_data`의 metadata 및 `MyDrive/ecg_data/cache`의 기존 packed raw/QRS 파일을 사용한다. Packed cache만 runtime 디스크에 복사하며 새 캐시를 만들거나 개별 ECG를 복사하지 않는다.
3. Control 학습·평가 → coarse 학습·평가 → 비교표/환자 bootstrap을 자동 실행한다. 최종 셀에 지표를 출력한다.

결과 위치: **`MyDrive/ecg_checkpoints/archive/coarse_readout/`**

- `readout_beat-readout-control_qrs-v1_seed42.pt`
- `readout_beat-readout-coarse_qrs-v1_seed42.pt`
- 각각의 `_validation/`, `_alignment/`
- `environment.json`, `comparison.csv`, `per_class.csv`, `paired_deltas.csv`, `alignment.csv`

폴더 전체를 로컬 **`checkpoints/archive/coarse_readout/`**에 공유한다. 코드/환경/worker가 같으면 완료한 arm만 건너뛴다. 중단한 epoch의 optimizer/RNG resume는 없으며 미완료 arm은 처음부터 시작한다. 환경이 바뀌면 새 `OUTPUT_DIR`에서 두 모델을 모두 실행한다.

CLI로 같은 프로토콜을 실행할 수도 있다:

```bash
python experiments/archive/coarse_readout/run.py --data-dir data/ptb-xl/1.0.3 --cache-dir data/cache --output-dir checkpoints/archive/coarse_readout --num-workers 2
```

## 구현 검증 범위

`model.py`에 구조만 추가하고 기존 paired 데이터·학습·이동 평가·notebook 출력 코드를 재사용한다. 기존 consistency 진입점은 유지한다. 공통 초기화/RNG, control 추론 동등성, bin 순서/최댓값, padding/빈 기록, gradient, 두 BN update, checkpoint 선택과 재로드, 실행 명령, 비교표의 공통 초기화 검사, notebook 코드 셀을 확인했다. 기존 A/B를 포함한 59개 테스트가 통과했다. 실제 캐시에서도 train 17,084 / validation 2,146 분리와 각 4개 샘플의 두 모델 forward를 확인했다. Optimizer step은 실행하지 않았다. 실제 Colab GPU 학습과 새 모델 성능은 아직 확인하지 않았다.
