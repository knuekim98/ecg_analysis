# 전체 ECG의 이질적 구조: 사전 지정 독립 탐색

실행 완료: [8회 학습 결과와 CPU 검증](RESULTS.md). 아래는 결과를 보기 전에 고정한 설계이며, 이후 결정한 [고정 3-seed 재현](../recurrent_replication/README.md)은 별도 기록한다.

2026-12-01. **학습 결과를 보기 전에 고정한 설계.** A의 개선 후보를 결합하지 않고 새로운 계열을 단독 평가한다. 목표는 5-superclass이며 앙상블/stacking, 신규 fold9/10 평가는 하지 않는다. 기존 raw mV packed cache를 그대로 사용하고 STFT는 GPU batch에서 계산하므로 새 대형 디스크 캐시가 필요 없다.

## 네 구조와 질문

1. `cnn`: 전체10초/100 Hz/12lead → Conv1d(32/64/128, kernel7/5/5, stride2/2/2, BN/GELU) → pointwise128→288→128 → 시간 mean/max → 128차원 head →5.
2. `bigru`: 위와 같은 CNN 앞단/동일 초기 stem 및 head, pointwise 경로 대신 bidirectional GRU(hidden64, 1layer). 125개 time step을 처리한다. 비슷한 context parameter 예산에서 장거리 순서 모델링을 비교한다. 두 전체ECG 모델의 차이도 완벽히 같은 function class는 아니며 A와의 비교는 입력·학습법까지 다른 pipeline 비교다.
3. `stft-power`: RMS로 나눈 전체파형의 STFT `log1p(abs(Z)^2)` → Conv2d(32/64/96/128, kernel3, stride(2,2)/(2,2)/(2,2)/(2,1), BN/GELU) → 시간 mean/max(주파수 위치5개 유지) →128→5. 12lead는 채널이며 그림으로 렌더링하지 않는다.
4. `stft-complex`: 같은2D network 계열에 `asinh(real(Z)), asinh(imag(Z))`의24채널을 넣는다. 파워표현이 잃는 위상/부호를 보존하는 후보이며 입력채널 수와 압축함수도 달라 **위상만의 순수 인과 대조라고 주장하지 않는다.** 첫conv parameter 차이를 보고한다.

STFT: Hann64samples(.64초), FFT128(제로패딩은 추가 실제 분해능이 아님), hop16(.16초), normalized=True, center=True/reflection padding, 65 frequency bins ×63 time frames. 원100 Hz가 가진 정보만 사용한다. 중심정렬 및 양방향 RNN은 완성된10초 기록의 offline 진단에 적합한 설계이며 실시간 causal 모델이 아니다. Record/lead별 표준화나 이미지 대비 정규화는 적용하지 않는다.

## 학습과 선택

- Labeled folds1–7 train/fold8 development, 환자 겹침 검사. A와 같은 label aggregation/CD,HYP,MI,NORM,STTC 순서. 공통 RMS를 labeled train만으로 적합하고 raw cache/RMS를 수정하지 않는다. Fold9/10 waveform을 학습·평가하지 않는다.
- Seed42, AdamW, **LR3e-4 및1e-3를 네 구조 모두에 적용: 총8 fits**. WD.01/batch128/max40epoch/patience8, gradient norm clip1, head dropout.2, 단일view BCE. JS/EMA/augmentation 추가 없음. 작은 고정 LR 대조를 한 뒤 해당 recipe 결과만 해석하며 큰 LR/폭/변환 grid로 늘리지 않는다.
- Checkpoint는 최소 unweighted validation BCE, 구조별 LR도 동일 BCE로 선택. AUROC로 epoch/LR/seed를 고르지 않는다. 두 LR 전체 결과를 공개한다. A의 기존patience5/two-viewJS와 다른 점을 기록하며 아키텍처만의 인과 효과로 보고하지 않는다.
- Float32/AMP off/TF32 off, deterministic algorithms strict, CUBLAS_WORKSPACE_CONFIG=:4096:8. 동일 환경 재현성을 검사하되 다른 hardware/library 간 bitwise 재현을 보장하지 않는다.
- Primary: 선택된 BiGRU−선택된 full-record CNN macro-AUROC. STFT-power 및STFT-complex의 CNN 대비 단독 성능도 사전 지정 secondary contrasts. 기존 A와의 비교는 같은fold8에서 별도 참고 대조. Macro-AP/5class/Fmax/비용 함께 보고. LR선택과 평가가 같은 개발fold인 탐색적 결과임을 유지한다.

## 검사·평가·종료

환자/label/순서/전처리 일치, checkpoint hash/CPU 재추론, 모델 shape/backward, power의 polarity불변과 complex의 부호보존, CNN/GRU shared initialization을 검사한다. 학습과 validation에 간결한 tqdm을 표시한다. Checkpoint·모든history·ECG/환자별 확률·클래스 지표를 저장하고 기존 연구 장부에 등록한다.

모든fit에 clean, deterministic Gaussian .02mV, slow baseline .05mV를 독립 평가한다. 두 스트레스는 기존 합성 변환을 raw단계에 적용하고 RMS는 다시 적합하지 않는다. QRS를 쓰지 않는 모델에 QRS-offset robustness를 0 하락으로 기입하지 않는다. 환자 paired bootstrap500회(고정seed42)로 선택된 모델 차이와class tradeoff를 요약하며 multiplicity와 모델/LR 선택 편향을 해결하지 않는 탐색적 CI임을 명시한다. 새 ensemble 확률/score는 계산하지 않는다.

핵심8fit가 끝난 뒤 단독 성능·class별 오류·합성스트레스·시간을 정리한다. 한 seed의 작은 양의 차이는 유망/미확정, 뚜렷한손실은 현recipe 중단으로 분리한다. 추가seed는 이번 구조 탐색의 필수 조건이 아니며, 명확한 양의 신호가 있고 남은 독립 방향 평가/분석 시간을 확보했을 때만 별도 사전설계한다. 새 계열 전체의 불가능성을 결론내리지 않는다.

```powershell
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --study global
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --action status
C:/ProgramData/anaconda3/python.exe tools/start_vast.py --action fetch
C:/ProgramData/anaconda3/python.exe experiments/active/global_architectures/analyze.py --checkpoint-dir checkpoints/active/global_architectures/RUN_ID
```

근거와 범위: [PTB-XL benchmark](https://arxiv.org/abs/2004.13701)는 CNN의 강한 성능을 보여 RNN 우위를 가정하지 않게 한다. [PyTorch2.14 GRU](https://docs.pytorch.org/docs/2.14/generated/torch.nn.GRU.html), [STFT](https://docs.pytorch.org/docs/2.14/generated/torch.stft.html)의 연산 규격을 사용했다. 여기의 작은 CNN–GRU/STFT 모델은 특정 논문의 재현이나 새 SOTA 모델이라는 주장이 아니다.
