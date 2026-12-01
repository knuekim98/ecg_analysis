# 외부 표현의 마지막 block 적응

2026-12-01, 적응 학습 전 고정. [동결 probe](../external_pretraining/README.md)에서 ST-MEM 사전학습 표현은 random보다 높았지만 현재 A의 개발 점수에는 미치지 못했다. 외부 표현의 선형 분리 한계인지, 적은 수의 encoder 층을 5-class에 적응시켜 줄일 수 있는지 확인한다. **기존 A, residual, EMA, pooling .5, noise, 3-crop과 결합하지 않는다.**

## 고정 대조

- 두 조건 모두 공식 ST-MEM encoder와 앞선 pretrained logistic head/scaler에서 시작한다. 출처 SHA·환자/ECG IDs·feature와 head SHA를 확인한다.
- Head-only: encoder 동결, head만 AdamW로 추가 학습. 이미 저장한 동일 중심9초 feature를 사용한다. 첫 예측은 원 probe와 수치 허용오차 내 같아야 한다.
- Last-block: 마지막 Transformer block(11)과 최종 LayerNorm, 같은 head만 학습한다. 앞의11개 block/embedding은 동결하며 종료 후 원 state와 다시 대조한다. 입력/encoder 계산은 원 vendor forward 그대로다.
- 두 조건 모두 train-only probe feature scaler를 고정한다. Feature가 바뀌었다고 validation이나 적응 후 feature로 다시 맞추지 않는다. 모델 평가 모드 유지(dropout0, BN없음). 새 증강·JS·다중crop 없음.

Primary **last-block−head-only macro-AUROC**. AP/5-class/Fmax/validation BCE/학습시간·trainable parameter도 보고한다. 원 동결 probe는 epoch0 reference로 별도 표시한다. A와의 숫자는 구조/입력/외부 학습/용량이 달라 참고값이며 외부 사전학습의 순수 효과가 아니다. QRS crop robustness는 서로 다른 입력 체계여서 여기서는 계산하지 않는다.

Train1–7/validation8, seed42, 같은 epoch별 훈련 ID 순서, unweighted BCE, AdamW headLR1e-4/encoderLR1e-5/weight_decay.01, 유효batch128(microbatch16×8, 마지막 batch는 실제 기록수로 평균), gradient norm clip1, 최대10epoch/patience3. AMP/TF32 off/float32, deterministic CUDA. 초기 epoch0도 validation BCE 선택에 포함해 적응 손실을 강제로 채택하지 않는다. Head-only의 feature cache와 온라인 encoder의 부동소수 계산은 처음4개 validation 기록에서 대조한다.

환자 paired bootstrap500회, 단일seed·반복development 사용의 한계 유지. Fold9/10 사용하지 않는다. 모든 epoch 진행/validation은 tqdm으로 표시한다. 개선이 명확하지 않으면 encoderLR/해제층 grid로 확대하지 않는다. 외부 표현의 기초 효과가 확인되었더라도 현재9초/z-score 입력과 A의 전압 보존 beat 표현의 차이는 남는다.

저장 artifact는 변경된 마지막block/norm/head/scaler와 공식 원encoderSHA를 포함한다. 복원하려면 [공식 고정 encoder](../external_pretraining/vendor/ORIGIN.md)가 필요하며 원85M weights를 실험별로 중복 저장하지 않는다. 비상업 연구 라이선스를 그대로 따른다. Encoder 전체CPU 재추론은 처음4기록, 전체 validation head replay는 별도 구분한다.

로컬 float64 affine head 대 원격float32 확률 오차 허용치는 기존 CPU검사와 같은2e-5로 사전 고정한다. Exported float32 CSV에서 지표를 다시 계산하며, threshold의 소수 직렬화만1e-7/나머지 지표1e-9 허용치를 사용한다.

```powershell
python tools/start_vast.py --study adapt --reference-dir /workspace/ecg_checkpoints/active/external_pretraining/20261201T064214Z
python tools/start_vast.py --action fetch
python experiments/active/external_adaptation/analyze.py --checkpoint-dir checkpoints/active/external_adaptation/<run-id>
```
