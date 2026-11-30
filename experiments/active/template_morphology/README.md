# 대표 박동 파형 보조 경로

**학습 완료: [결과와 결정](RESULTS.md).** 평균·중앙값 보조 경로의 이득이 확인되지 않아 기존 JS 모델을 유지한다. 아래는 재현용 사전 설계다.

2026-12-01 사전 지정. Masked waveform 초기화가 AUROC·AP·crop robustness를 낮춰 random initialization + two-view JS를 유지한다. 다음 질문은 **개별 beat 정보를 유지하면서 대표 파형을 추가하면 5-superclass 분류가 개선되는가?**이다.

| 조건 | 원래 개별 beat 경로 | 보조 파형 |
| --- | --- | --- |
| control | Beat CNN → class-attention | 없음 |
| mean | 동일 | 유효 beat 파형의 위치별 산술평균 |
| median | 동일 | 유효 beat 파형의 위치별 중앙값 |

평균 대조는 단순히 두 번째 파형 경로가 생긴 효과와 중앙값 통계의 효과를 구분한다. [PTB-XL+](https://physionet.org/content/ptb-xl-plus/1.0.1/)에 median beat 자료가 있다는 점이 대표 형태 정보의 동기다. 이 실험은 자체 QRS window로 직접 계산하며 PTB-XL+ 파일·자동 진단·상용 median 생성 알고리즘을 사용하거나 재현하지 않는다.

## 구조와 고정 조건

- 같은 12-lead, 100 Hz, raw mV/train-only RMS, QRS500 consensus, R−0.30/+0.50초 window를 사용한다. 개별 beat 및 빈 record를 유지하고 padding은 통계에서 제외한다. 짝수 개의 중앙값은 가운데 두 값의 평균이다.
- 보조 파형도 **동일 encoder의 weight**로 처리한다. 클래스별 `tanh(gate)`를 곱해 class-attention feature에 더한다. 5개 gate는 0으로 초기화하므로 세 조건의 초기 출력·나머지 weight·RNG가 같다. Control에도 비활성 gate를 두어 모두 215,466 parameters다.
- 보조 경로의 BN은 running statistics를 사용하고 업데이트하지 않는다. Affine/convolution에는 gradient가 흐른다. 원래 개별 beat 경로의 BN 업데이트는 기존처럼 optimizer step당 두 번이다. 따라서 추가 파형 때문에 BN의 업데이트 횟수가 늘어나는 혼동을 피한다.
- 두 crop 각각에서 자기 beat의 대표 파형을 계산한다. Offset 검사에서도 이동한 입력으로 다시 계산한다. 다른 record나 validation 통계를 template에 사용하지 않는다.
- Train folds 1–8, validation fold 9, seed 42, AdamW lr 3e−4/weight decay .01, batch 128, 최대 40 epochs/patience 5, two-view ±4 samples + Bernoulli JS weight 1을 고정한다. Checkpoint 선택은 원래 crop의 validation BCE다. Fold 10은 사용하지 않는다.

## 평가와 결정

Primary macro-AUROC와 macro-AP, 클래스별 AUROC/AP, sample-centric validation-tuned Fmax 및 ±20/±40 ms robustness를 함께 본다. 사전 대비는 mean−control, median−control, median−mean이다. 환자 단위 paired bootstrap 500회는 고정 weight의 불확실성만 나타내며, seed 변동·다중 비교·반복 validation 선택을 보정하지 않는다.

Clean AUROC의 작은 상승만으로 채택하지 않는다. AP/MI/HYP와 최악 offset 결과를 함께 확인한다. 효과가 없으면 기존 JS 모델을 유지하며 template 설정을 사후 grid로 늘리지 않는다. 개별 비정상 beat를 평균·중앙값이 약화할 수 있으므로 원래 개별 beat 경로를 대체하지 않는다.

## 실행

```powershell
python tools/start_vast.py --study template
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch
```

접속 설정은 Git에서 제외되는 `.ssh/vast.json`을 사용한다. [Vast 안내](../../../tools/VAST.md). 직접 실행 시에는 `python experiments/active/template_morphology/run.py --num-workers 2`를 사용한다. 결과는 실행 시각별 새 폴더에 보관한다. 기본 epoch/batch를 사후 변경하지 않는다.
