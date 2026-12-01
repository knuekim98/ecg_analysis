# Development 주석·중복 감사

2026-12-01 분석 전 정의. 학습데이터양 곡선과 병행하여 기존 계획의 미점검 주석 가설을 확인한다. 새학습·라벨수정·record삭제를 하지 않는다.

- Folds1–8의 labeled ECG만 waveform hash 검사. Raw100Hz 전체10초12lead float32 byte equality로 완전중복을 찾고 같은환자/다른환자, train1–7↔val8 여부를 구분한다. 이것은 근접중복이나500Hz만의차이를배제하는검사가아니다.
- 고정IEEE class-attention+JS control(`latent_pretraining/20261201T042903Z`의random control) fold8 예측을 사용한다. 이후실험결과를보고 모델을고르지않는다.
- [공식 데이터 설명](https://physionet.org/content/ptb-xl/1.0.3/)에 따라 likelihood0은unknown이며negative가아니다. Presence기반5-superclass 정답은유지한다. 같은superclass에여러코드가있으면positive likelihood 최대값을설명용proxy로사용하고,모두0이면unknown으로둔다. 확률calibration을가정하지않는다.
- Train1–7/val8의human validation, second opinion, auto-generated report, class별confidence분포를보고한다. Fold9/10 파형·예측을열지않는다. 공식9/10은human검토군이므로내부8과최종평가의주석분포가같다는가정은피한다.
- Fold8record BCE와human미검토/second opinion/자동초안/명시confidence1–79포함/unknown class포함의연관을확인한다. Binaryfeature별 OLS, 환자cluster CRV1, label-pattern/age-band/sex 보정이primary, device보정은민감도다. 다섯primary비교에BH를보고한다. 잠재적질병복잡도·annotation과정혼동이남으며인과·라벨오류율로해석하지않는다.
- Class별positive의unknown/1–79/80–100 및negative를분리하여BCE·예측확률·고정.5FN수를설명한다. Positive-onlygroup의AUROC를계산하지않는다. 다른집단의AP차이를단독으로품질차이로결론내리지않는다.
- 근거가강하면라벨지우기보다bounded confidence training등의독립가설을별도설계한다. 그렇지않으면현재학습label을유지한다.

```powershell
python experiments/reference/annotation_audit/analyze.py
```
