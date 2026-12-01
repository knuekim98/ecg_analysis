# 외부 사전학습: 동결 표현의 첫 대조

2026-12-01, 결과를 보기 전 고정. 환자 수 곡선에서 독립 정보의 가치가 남았고, 같은 PTB-XL train 자료만 이용한 masked/VICReg 초기화는 손실이었다. 따라서 외부 표현을 확인한다. **기존 A와의 조합·distillation·fine-tuning을 먼저 하지 않는다.** 이 실험은 공개 표현의 재사용 가능성을 판단하는 linear probe이며 최종 새 기준 모델을 선정하는 실험이 아니다.

## 출처와 비교 적격성

- [ST-MEM 논문 §4.1](https://arxiv.org/html/2402.09450v2)은 Chapman/Ningbo/CODE15를 사전학습 자료로 명시한다. PTB-XL을 사용했다고 명시하지 않는다. 실제 사전학습 record 목록이 공개 checkpoint에 포함되지는 않아 개별 환자 중복을 독립 재검증한 것은 아니다.
- [공식 저장소](https://github.com/vuno/ST-MEM)의 encoder 링크를 사용한다. 다운로드340,663,413 bytes, SHA256 `6f63d370fd1a2ccf2fbddd681571adf985eeae3f652973f0071342a39b7793d6`. Torch `weights_only=True`로 검사했다. 저장 epoch799, 800epoch 설정, 250Hz/2250 samples/patch75/12lead를 확인했다. 모델 state166항목이다.
- [ECG-JEPA](https://github.com/kweimann/ECG-JEPA)의 All-data recipe는 PTB-XL folds1–8을 포함해 현재 dev8의 외부 사전학습 대조로 사용하지 않는다. MIMIC-only 설정은 별개지만 이번에 공개 weight를 확보하지 않았으므로 비교 대상으로 넣지 않는다.
- ST-MEM 코드는 [고정 commit](https://github.com/vuno/ST-MEM/tree/311c6446894dee4126db8d2520024e9f62cf1616)과 CC BY-NC4.0을 보존했다. [변경/저작권 기록](vendor/ORIGIN.md)을 따른다. 비상업 연구용이며 외부 encoder 파일은 Git에 재배포하지 않는다.

## 사전 고정한 두 조건

1. **Random frozen:** 같은 ST-MEM ViT-B/75 encoder를 CPU seed42로 초기화하고 동결한다.
2. **Pretrained frozen:** 같은 구조에 위 encoder state를 strict load하고 동결한다.

같은 768차원 평균 표현에 class별 독립 L2 logistic regression 5개를 학습한다. 각 조건의 train feature만으로 coordinate별 mean/std를 적합한다. C1.0, solverLBFGS, tol1e-6, max_iter2000, class_weight=None를 고정하며 validation로 C를 고르지 않는다. 다중 label을 그대로 사용하고 동시 질환 기록을 제외하지 않는다. Random frozen은 외부 초기 표현의 효과를 위한 대조이며, 같은 크기의 end-to-end supervised 학습 대조를 대신하지 않는다.

원 study와 같은 train1–7 14,955 ECG/validation8 2,129 ECG, 환자 분리 유지. GPU float32/TF32·AMP off, encoder eval/frozen. Validation8은 마지막에 한 번 계산하고 fold9/10 waveform·예측은 사용하지 않는다.

입력은 이미 검증된 원500→250Hz high 캐시다. 각10초 기록의 중심9초 하나를 자른 뒤, 공식 설정과 같이5차0.67Hz high-pass→5차40Hz low-pass의 zero-phase filter와 기록 전체12lead 공동 z-score를 적용한다. 극소std<1e-8만0으로 처리하고 모든 기록을 유지한다. Polyphase resampling은 공식 코드의 Fourier resampling과 다르다. 두 arm에 정확히 동일하게 적용하며 원 논문 수치의 재현을 주장하지 않는다. A의 전압 보존 전처리는 그대로 둔다.

**Primary pretrained−random macro-AUROC**, 보조 macro-AP/5-class/Fmax/비용과 환자 paired bootstrap500회. Fmax는 sample-centric validation-tuned 값이다. 이 탐색에서는9초 중심crop만 평가한다. QRS token 이동 robustness와 다른 검사이므로 기존 A의 robustness와 수치로 비교하지 않는다.

기존 A보다 높거나 낮은 점수는 구조·입력·사전학습·용량이 함께 다른 참고값이다. 두 동결 모델의 차이가 양수여도 기존 A에 유익한 정보나 fine-tuning 성공을 보장하지 않는다. 후속 결정은 실제 class별 오류·비용을 본 뒤 별도 실험으로 한다. 외부 대규모 모델에 맞춰 범위를 자동 확장하지 않는다.

## 검증과 실행

원 가중치SHA/모델strict loading/입력캐시SHA를 검증하고 train/val ID·patient 분리를 재검사한다. 두 표현의 feature·head계수·scaler를 저장하며 처음4개 validation 기록은 같은 weight의CPU/GPU feature도 대조한다. 로컬에서는 전체 저장 feature에서 head 예측을 재계산해 label·ID·확률을 확인한다. 이 과정은 원 전체 encoder의 로컬 재추론과 구분한다.

```powershell
python tools/start_vast.py --study external
python tools/start_vast.py --action fetch
python experiments/active/external_pretraining/analyze.py --checkpoint-dir checkpoints/active/external_pretraining/<run-id>
```

추가 의존성 `einops==0.8.1`. Encoder용34만KB 파일은 공식 README의 공개 링크에서 별도 다운로드하여 지정SHA와 일치해야 한다. 기존 GPU 실험과 동일한 lock 아래 순차 실행한다.

새 서버에서의 준비 명령은 `python experiments/active/external_pretraining/prepare_encoder.py --output /workspace/ecg_transfer/external_stmem/encoder.pth`다. 기존 파일이 다르면 덮어쓰지 않는다. 공개 가중치에는 저자의800epoch 사전학습 비용이 이미 들어 있으며, 이번 보고의 feature 추출/선형head 시간은 그 비용을 포함하지 않는다.

실행 점검: 첫 `20261201T063446Z` 작업은 random feature 추출 후 첫head에서 CPU thread140개 oversubscription을 확인했다. 성능 결과가 나오기 전에 중단하고 BLAS4threads만 추가 고정해 새 source/run에서 처음부터 다시 실행한다. C/optimizer tolerance/데이터·모델은 변경하지 않는다. 중단 작업은 비교 결과에 포함하지 않는다.
