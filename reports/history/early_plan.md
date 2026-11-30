> Historical planning record. Subclass/hierarchy training was not adopted. Current scope: five superclass labels. See [current summary](../RESEARCH_SUMMARY.md).

# PTB-XL 연구 계획



## 질문과 평가 규칙



ECG의 박동 단위 형태와 기록 전체의 맥락(A), 그리고 유도 간 관계(B)를 명시적으로 모델링하면 현재 CNN과 CNN-stem Transformer보다 진단 분류가 개선되는가?



- 데이터: PTB-XL 1.0.3, 100 Hz, 5개 diagnostic superclass의 다중 라벨 분류. 공식 환자 분할의 fold 1–8을 학습, fold 9를 검증에 사용한다. Fold 10은 모델 선택에 사용하지 않는다.

- 주 지표: validation macro-AUROC. 보조 지표: sample-centric Fmax, 클래스별 AUROC/AUPRC. 비교에는 같은 라벨·입력·분할·seed를 사용하고, 유망한 실험은 3개 이상 seed와 환자 단위 bootstrap으로 확인한다.

- 과거 4-label test 점수와 새 5-label 결과는 직접 비교하지 않는다. 공식 논문의 test 점수도 전처리와 사전학습 조건을 맞춘 뒤 해석한다.

- 문헌의 AUROC/F1 수치는 성능 향상의 방향을 가늠하는 참고로 사용하며 고정 통과선으로 삼지 않는다. Fmax와 micro/macro-F1을 구별한다. 현재 프로젝트의 기존 모델과 같은 조건으로 비교하고, 전체/클래스별 성능·정렬 안정성·효율·오류 유형을 함께 판단한다. XResNet 등 외부 대조군 재현은 진행하지 않는다.



## 순서



1. **데이터·전처리 감사 — 완료.** 라벨 수와 동시 진단 분포를 확인하고, 원 신호의 유도별 전압 분포·유도 간 선형 관계를 기록별 정규화 캐시와 비교했다. 결과: [data_audit.md](../../experiments/reference/data_audit/RESULTS.md).

2. **기존 baseline 오류 분석 — 완료.** 5-label 체크포인트의 fold 9 예측, 클래스별 AUROC/AP, 공유 오류, 동시 진단·신호 품질별 오류를 분석했다. [결과와 후속 실험 결정](../../experiments/reference/preprocessing_audit/record_zscore/FINDINGS.md), [상세 표·그림](../../experiments/reference/preprocessing_audit/record_zscore/REPORT.md). HYP, 특히 STTC 비동반 HYP가 공통 약점이므로 전압을 보존하는 전처리 대조 실험을 우선한다. 실행: `python experiments/reference/preprocessing_audit/error_analysis.py`.

3. **전처리 대조 실험 — seed 42 평가 완료, 3-seed 확인 보류.** Train-only 공통 RMS로 CNN macro-AUROC 0.9009→0.9177, Transformer 0.8931→0.9168을 확인했다. HYP 및 STTC 비동반 HYP에서도 개선됐다. [비교 결과](../../experiments/reference/preprocessing_audit/train_rms/FINDINGS.md). 사용자 요청으로 3-seed Colab 실험은 뒤로 미루고 접근 A를 우선한다.

4. **접근 A — 3단계 분석 완료, 대표 모델 고정.** [결과와 결정](../../experiments/reference/beat_models/stage3_jitter/RESULTS.md). Beat-Mean-Jitter의 validation macro-AUROC/Fmax는 0.93118/0.80697이며, crop offset ±40 ms 범위의 최악 AUROC는 0.81765→0.91698로 개선됐다. Clean AUROC 증가는 +0.00211로 환자 bootstrap 구간이 0을 포함한다. Transformer/jitter 크기 튜닝을 더 진행하지 않는다. 3-seed 확인은 보류한다.

5. **접근 A 4단계 — 분석 완료, 두 참조 보존.** [결과](../../experiments/reference/beat_models/stage4_pooling/RESULTS.md). Class-Attention은 원래 위치의 최고 점 추정 AUROC/Fmax 0.93170/0.80849지만, Mean-Jitter 대비 차이 +0.00052의 환자 bootstrap 구간이 0을 포함한다. HYP와 정렬 안정성은 Mean-Jitter가 더 좋다. 같은 encoder에서 균등 집계를 강제하면 class-attention의 AUROC가 0.93009로 낮아져 집계가 실제 기여함을 확인했다. 두 모델을 보존하고 pooling/Transformer/jitter 튜닝은 멈춘다.

6. **접근 B — 1–4단계 분석 완료, 현재 튜닝 종료.** [4단계 결과](../../experiments/archive/lead_geometry/stage4_contrast/RESULTS.md): neighbor/scrambled AUROC 0.931214/0.931972. Geometry 이득과 A 대비 개선은 확인되지 않았다. 기존 A 두 대표와 B 기록을 보존한다.

7. **입력·하위군 감사 완료, subclass supervision Colab 준비.** [감사 결과](../../experiments/reference/context_windows/FINDINGS.md): fold 9 전체의 자동 fiducial을 확인했다. P 문맥 누락은 있지만 어려운 오류와 단순 대응하지 않았고, 다른 CD 코드가 없는 1AVB/IVCD가 약했다. 새 실험 (reverted; no active implementation)은 기존 A 구조/window를 유지하며 23개 subclass 보조 loss 0 대 0.3을 비교한다. 같은 218,428개 파라미터와 초기 주 출력을 갖고 validation 선택은 주 5-label BCE만 사용한다. 새 cache는 필요 없으며 `hierarchy/colab_train.ipynb`에서 실행하고 `MyDrive/ecg_checkpoints/approach_hierarchy/`에 저장한다. Fold 10과 3-seed는 계속 보류한다.

8. **통합과 정리.** 동일 조건에서 성능·연산량·오류 유형을 같이 보고한다. 보조 supervision을 평가한 뒤 문맥 확장이나 사전학습의 우선순위를 다시 정한다.



## 근거와 해석 범위



- [PTB-XL 원본 및 공식 분할](https://physionet.org/content/ptb-xl/1.0.3/), [공식 benchmark](https://github.com/helme/ecg_ptbxl_benchmarking): 5개 superclass, 환자 단위 fold, macro-AUROC 중심 비교.

- [Beat-Synchronous Tokenization (2026, preprint)](https://arxiv.org/abs/2608.30367): beat token은 고정 patch보다 짧은 시퀀스와 소폭의 PTB-XL AUROC 개선을 보고한다. 사전학습 설정이 달라 직접적인 예상 성능으로 사용하지 않는다.

- [Lead Analysis (2025)](https://www.mdpi.com/2079-9292/14/16/3211): lead 조합과 그룹 기반 융합을 비교한다.

- [ST-MEM (ICLR 2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/412fb8623bf8b6d56fb6285ea295447e-Abstract-Conference.html), [CLOCS (ICML 2021)](https://proceedings.mlr.press/v139/kiyasseh21a.html): 시간·유도 관계를 활용한 표현 학습의 후속 참고 문헌.
