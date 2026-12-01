# 원본 추가 대역: 같은 250 Hz 입력에서 대조

2026-12-01 사전 설계. [입력 해상도 후보](../../../reports/RESEARCH_PLAN.md)를 독립 검증한다. EMA·추가 residual·3-crop 평균·checkpoint 선택 변경은 결합하지 않는다.

256개 표본(공식 folds1–8별 무작위32개, seed42)을 읽은 사전 감사에서 제공100 Hz 대 원500→100 Hz 상관계수 중앙값 .9960, 추정 gain .9951, 255/256개의 최적 lag가0 ms였다. 추가 대역 RMS/전체 RMS 중앙값은 .0489였다. 이는 진단 정보의 입증이 아니며 잡음일 수도 있다. 원 제공100 Hz와 새 resampling의 필터가 같지 않으므로 제공100 보간과 원500을 주 대조로 삼지 않는다.

## 비교와 고정 조건

- Low/control: 같은 원500 Hz를 100 Hz로 anti-alias downsample 후250 Hz로 보간.
- High: 원500 Hz를250 Hz로 anti-alias downsample.
- 양쪽 모두 SciPy `resample_poly`, Kaiser β5, line padding, float32/mV. 변환은 전체10초에서 수행한 후 beat를 잘라 경계 필터 차이를 줄인다. Low도 완벽한 brick-wall 필터는 아니므로 비교는 이 두 전처리 경로의 추가 대역 효과다.
- 양쪽 12×200 sample, 0.8초, 동일235,685 parameters. Conv kernels17/13/5, strides1/5/2 → 기존과 같은20 temporal cells. 공통 class-attention/head 유지. 명목 convolution receptive field196 ms(기존190 ms). 원100 Hz 모델 대비 용량/stride도 변하므로 과거 점수 차이를 순수 해상도 효과라고 해석하지 않는다.
- 기존100 Hz 기준의 token ID·complete mask·timing을 유지하고 중심을 `round(centre100×2.5)`로 옮긴다. 두 arm에 같은 최대2 ms 격자 반올림이 적용된다. Jitter는 기존−40~+40 ms/10 ms grid, 평가−40/−20/0/+20/+40 ms.
- RMS는 기존 원100 Hz train folds1–7에서 한 번의 동일 공식으로 계산하여 양쪽에 공유한다. 대역마다 별도 정규화하여 전압 차이를 지우지 않는다.
- Seed42, train1–7/validation8, AdamW3e-4/wd.01/batch128/max40/patience5, two-view JS1, 최소validation BCE 선택. Float32, AMP/TF32 off.
- Primary **high−low macro-AUROC**, 환자 paired bootstrap500회. Macro-AP, 5-class, Fmax, crop robustness, 시간/저장비용 보고. 유망하면 별도 고정seed 확인을 고려하고, 명확한 손실이면 미세 filter/Hz grid를 늘리지 않는다.
- Folds9/10 waveform은 새 캐시·감사·학습·평가에 사용하지 않는다. 공식 test와 문헌의 숫자에 직접 비교하지 않는다.

## 재현

```powershell
python experiments/active/input_resolution/audit.py
python experiments/active/input_resolution/prepare.py
python experiments/active/input_resolution/transfer.py
python tools/start_vast.py --study hz
python tools/start_vast.py --action fetch --sftp
python experiments/active/input_resolution/analyze.py --checkpoint-dir checkpoints/active/input_resolution/<run-id>
```

추가 캐시 두 배열은 각각약2.05 GB이며 학습 코드가 원본 WFDB를 다시 읽지 않는다. manifest의 record 순서·transform·SHA-256을 검증하고 전송한다.

느린 로컬 업로드의 대안은 `remote_source.py`다. [공식 공개 S3 미러](https://physionet.org/content/ptb-xl/1.0.3/)에서 labeled folds1–8의 필요한500Hz `.hea/.dat`만 다운로드하고 공식SHA를 대조한다. 별도build directory에서 캐시를 만든 뒤, 로컬에서 생성한 `--expected-manifest`의 전체배열SHA와 동일할 때만 `--cache-dir`에 승격한다. 기존파일을 덮어쓰지 않으며 새 네트워크 서비스/포트가 필요 없다. 원500Hz 두 기록의 변환이 NumPy/SciPy 환경 차이에도 bit-identical한 것을 먼저 확인했고 전체배열 일치는 최종승격 시 다시 검사한다.

근거: [PhysioNet PTB-XL1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)는 원500 Hz/다운샘플100 Hz를 제공한다. [원 benchmark Appendix II/Table VI](https://arxiv.org/pdf/2004.13701)는500 Hz의 일관된 우위를 보이지 않았다. [SciPy resample_poly](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html)는 FIR 기반 polyphase 변환과 padding 동작의 구현 근거다. 이번 beat-level 대조의 성능은 새 실험으로 판단한다.
