# PTB-XL 5-superclass ECG 연구

CD · HYP · MI · NORM · STTC의 다중 라벨 분류를 연구한다. 기본 비교는 공식 folds 1–8 학습 / fold 9 검증이며, 내부 후보 점검은 folds 1–7 학습 / fold 8 검증으로 별도 표시한다. 새로운 실험에서 fold 10은 사용하지 않는다.

**처음에는 [후보 확정 결과](experiments/active/candidate_finalization/RESULTS.md), [연구 요약](reports/RESEARCH_SUMMARY.md), [근거별 후보](reports/CANDIDATES.md)를 읽는다.** 신규21개 학습 궤적과33개 단독 checkpoint 점검을 마쳤다. 원 A 기준, EMA .99,250 Hz 입력 경로, CNN–BiGRU .2를 첫 결합 단계의 범위로 정했고 Gaussian/선형 추세 제거/GELU/기저선 증강은 예비로 고정했다. [다음 계획](reports/NEXT_STUDY.md)은 제한된 앙상블·조합 비교이며 아직 실행하지 않았다. [최종 평가](reports/EVALUATION_PROTOCOL.md)와 [문헌 비교 조건](reports/LITERATURE_COMPARISON.md)을 구별한다.

## 파일을 찾는 기준

**독립 방향 평가와 후보 확정을 완료했다.** A 내부 대조는 원 class-attention + JS, 전체 파형 모델은 별도 single-view BCE 대조다. [고정 후보 목록](experiments/active/candidate_finalization/FROZEN_CANDIDATES.json)에 설정·역할·checkpoint SHA를 기록했다. 완료 범위와 다음 결합 단계는 [연구 계획](reports/RESEARCH_PLAN.md)을 따른다.

```text
ecg/                          공통 데이터·모델·학습·평가 코드
  baseline/                   고정한 CNN / AE-Transformer baseline
  beat/                       beat encoder, pooling, 공통 실험 실행 코드
experiments/
  active/candidate_finalization/ 21개 학습 궤적·33개 모델 감사, 주/예비 후보 확정
  active/global_architectures/ 전체10초 CNN/BiGRU 및 STFT power/complex 2D CNN
  active/recurrent_replication/ 고정 LR의 CNN/BiGRU 3-seed 단독 평가
  active/normalization_context/ 기록별 BN 기여 / 선형 추세 제거의 독립 대조
  active/encoder_capacity/     원100 Hz parameter-matched 폭 대조
  active/checkpoint_selection/ 선택fold7 / 평가fold8의 BCE·AUROC·AP 비교
  active/input_resolution/    같은250 Hz 입력에서 원500 Hz 추가 대역 비교
  active/encoder_depth/       같은 용량의 temporal/pointwise residual 대조
  active/residual_ema/        3경로/6checkpoint factorial 및 고정3-seed 확인
  active/crop_average/        고정3-crop 추론, clean/robustness 분리 분석
  active/anti_alias/          고정 저역통과 대조와 TF32/CPU 정밀도 감사
  active/extended_context/    0.8초 anchor / 1.2초 padded / real 대조 완료
  active/nonlinear_readout/   기존 / affine / GELU head 3조건 대조 완료
  active/class_balance/        조합 기여 가중 대조 완료, 오류·tradeoff 분석
  active/weight_averaging/     online / EMA 3-seed·fold-9·decay 대조 완료
  active/ranking_loss/         단일 seed 및 3-seed 대조 완료, 결과·재현 코드
  active/quantitative_features/ RR·형태·전압 특징의 내부·확인 대조 완료
  active/template_morphology/ 개별 beat + 평균/중앙값 파형 대조 완료
  active/masked_pretraining/  사전학습 대조 완료, 결과·재현 코드 보존
  reference/                  보고서 본문에 필요한 기준·핵심 실험
    baselines/                baseline 재현 노트북
    data_audit/               데이터 및 QRS 점검
    preprocessing_audit/      record z-score → train RMS 비교
    beat_models/              beat 도입, jitter, mean/class-attention과 필수 대조
    crop_consistency/         two-view / JS 비교
    context_windows/          P/QRS/T 문맥 및 오류 분석
    quality_morphology/       고정 JS의 품질·형태 분석 및 beat 제거 대조
  archive/                    현재 채택하지 않은 탐색 실험
    lead_geometry/           8-lead, 재구성, 기하 관계, temporal/contrast
    lr_schedule/              constant / cosine
    temporal_scale/           dilated multi-scale
    coarse_readout/           coarse temporal bins
reports/                      연구 요약·전체 checkpoint 목록·대표 그림·후속 구상
tools/                        캐시 준비, 경로 이전, 연구 목록 생성
tests/                        공통 및 실험별 검증
checkpoints/                  reference / archive / active (Git 제외)
outputs/                      같은 분류의 상세 분석표·그림 (Git 제외)
data/                         metadata, 원본, packed cache (Git 제외)
```

`reference`에는 결론을 검증하는 대조군도 포함한다. `archive`는 삭제 목록이 아니라, 현재 후속 학습에 사용하지 않는 연구 기록이다. 각 실험의 `README.md`는 설계·실행법, `RESULTS.md`는 결과·해석, `colab.ipynb`는 재현 진입점이다. 옛 stage 번호에는 의미 있는 이름을 붙였다.

- [핵심 결과와 실험별 결정](reports/RESEARCH_SUMMARY.md)
- [전체 checkpoint 목록 및 지표](reports/CHECKPOINTS.md) · [CSV/해시](reports/checkpoints.csv)
- [후속 연구 구상과 누적 결정](reports/RESEARCH_PLAN.md)
- [이전 경로 → 새 경로와 보존 규칙](reports/REORGANIZATION.md)

## Ensemble 데모

[데모 페이지](docs/index.html)는 PTB-XL fold 9에서 다섯 단일 라벨 기록과 `CD + MI` 다중 라벨 기록을 보여준다. Fold 9에서 정한 클래스별 threshold를 적용했을 때 정답과 예측이 일치한 예시를 골랐다. 중간 activation은 각 모델의 seed 42에서, 최종 확률은 논문의 고정 checkpoint 9개에서 추출한다.

로컬에서는 `python -m http.server 8000 --directory docs` 실행 후 `http://localhost:8000`을 연다. GitHub Pages에서는 데모 파일을 올린 브랜치의 `/docs`를 배포 소스로 선택한다. [GitHub Pages 설정](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

데모 데이터 재생성에는 프로젝트의 캐시와 논문 checkpoint가 필요하다. 프로젝트 루트에서 `python tools/export_ensemble_demo.py`를 실행한다. 브라우저는 이 단계에서 저장한 결과를 재생한다.

## Vast 학습과 기존 Colab 재현

Vast.ai는 **[자동 실행·상태 확인·다운로드 안내](tools/VAST.md)**를 사용한다. 현재 접속 정보는 로컬 `.ssh/vast.json`에 저장하며 기존 서버 캐시를 재사용한다.

```powershell
python tools/start_vast.py --study template
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
```

아래 Colab 절차는 이전 사전학습 대조를 재현할 때 사용한다.

1. 기존 Drive 결과도 정리하려면 **[checkpoint 이전 노트북](https://colab.research.google.com/github/knuekim98/ecg_analysis/blob/main/tools/colab_migrate_checkpoints.ipynb)**을 한 번 실행한다. `/MyDrive/ecg_checkpoints` 안에서 이동하며 원본 ECG는 건드리지 않는다. 로컬 checkpoint는 이미 정리했다.
2. **[Masked pretraining Colab](https://colab.research.google.com/github/knuekim98/ecg_analysis/blob/main/experiments/active/masked_pretraining/colab.ipynb)**을 GPU 런타임에서 실행한다. `MyDrive/ecg_data`와 그 안의 `cache`를 그대로 사용한다.
3. 결과 폴더 `MyDrive/ecg_checkpoints/active/masked_pretraining/` 전체를 로컬의 같은 상대 경로에 공유한다. 모델과 `_validation`, `_alignment`, 실행 설정을 함께 보관한다.

새 폴더명에 `_colab` / `_local`을 붙이지 않는다. GPU·PyTorch·worker 정보는 `environment.json`과 `run.json`에 남긴다. 기존 결과를 보존한 재실험은 `--output-dir`에 별도 경로를 지정한다.

## 공통 명령

프로젝트 루트에서 실행한다. Colab 노트북에 의존성 설치와 packed cache 복사 과정이 들어 있다.

```bash
# 단위 검증 (torch, numpy, pandas, scipy, sklearn, statsmodels, matplotlib, tqdm, wfdb 필요)
python -m unittest discover -s tests -v

# 저장된 결과만으로 목록과 대표 그림 재생성 (추론·학습 없음)
python tools/build_research_index.py

# 기존 모델의 validation 평가
python ecg/beat/evaluate.py --checkpoint checkpoints/reference/beat_models/a_beat-class-attention-jitter_qrs-v1_seed42.pt
```

평가의 주 지표는 macro-AUROC, 보조는 macro-AP와 클래스별 지표다. Fmax는 validation에서 임계값을 탐색한 sample-centric 지표다. 기존 대화의 micro-F1이나 문헌의 test AUROC와 섞어서 비교하지 않는다. Ranking과 EMA 내부 대조의 3-seed 확인은 완료했고 baseline 전체의 3-seed 확인은 보류 상태다.
