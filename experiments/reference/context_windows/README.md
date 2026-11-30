# ECG window/context audit

B4까지 해부학적 유도 관계의 추가 이득은 확인되지 않았다. 새 모델 학습을 추가하기 전에 현재 `R−300 ms .. R+500 ms` 입력이 같은 박동의 P/QRS/T 구간을 얼마나 담는지 측정한다.

참고 자료는 [PTB-XL+ 1.0.1](https://physionet.org/content/ptb-xl-plus/1.0.1/)의 **ECGDeli global 자동 fiducial**이다. PTB-XL 1.0.3에서 파생된 공개 자료이며, 500 Hz WFDB 주석에 파형의 onset/peak/offset이 있다. 전문가 ground truth가 아니고 질환 전반의 정확도가 보장되지 않으므로 이번 결과는 가설 점검용이다. 원 논문: [Strodthoff et al., Scientific Data 2023](https://doi.org/10.1038/s41597-023-02153-8).

## 실행

프로젝트 `.venv`에 이미 있는 numpy/pandas/wfdb/matplotlib/requests/tqdm를 사용한다. Torch/sklearn 또는 Matlab은 필요 없다.

```powershell
.venv/Scripts/python.exe -m unittest tests.test_context_windows
.venv/Scripts/python.exe -u experiments/reference/context_windows/audit_windows.py --download
& 'C:/ProgramData/anaconda3/python.exe' -u experiments/reference/context_windows/inspect_errors.py
```

첫 실행은 **validation fold 9의 2,146개 global 주석만** `data/ptb-xl-plus/1.0.1/fiducial_points/ecgdeli/`에 저장한다. 전체 PTB-XL+나 개별 lead 주석, 새 waveform cache를 받지 않는다. 연결을 재사용하고 최대 네 요청을 병렬 실행한다. 기존 파일을 재사용하며 tqdm로 진척도를 표시한다. 이후에는 `--download` 없이 로컬 자료만 읽어 재현한다.

결과는 `outputs/reference/context_windows/`의 `annotation_status.csv`, `records.csv`, `beats.csv`, `coverage.csv`, `provenance.json`, `p_coverage.png`에 저장한다. 모델 checkpoint와 기존 QRS/raw cache는 수정하지 않는다. Fold 10 추론/학습과 새 모델 학습은 수행하지 않는다.

## 측정 정의

- 기존 QRS cache의 **완전한 80-sample token만** 사용한다. 모델과 같은 100 Hz rounding 후 500 Hz 주석 좌표에 맞춘다.
- XQRS token과 ECGDeli R을 ±100 ms 안에서 일대일로 연결한다. 이는 자동 검출기 간 일치도이며 expert 기준의 정확도가 아니다. 매칭 실패와 주석 부재는 분모와 함께 보고한다.
- 인접한 ECGDeli R 사이에서 P/QRS/T marks를 조합한다. 없는 mark를 정상이나 포함 성공으로 간주하지 않는다. 기록 끝에서 잘린 P/T interval도 완전한 주석으로 쓰지 않는다.
- **Same:** 대응하는 자기 박동 window에 구간 전체가 들어가는가?
- **Any:** 다른 token을 포함해 단일 window 하나에 온전히 들어가는가?
- **Union:** 여러 window가 덮는 전체 시간 영역에 구간 전체가 들어가는가? 여러 token에 나뉜 경우도 포함한다.
- 박동을 합친 비율과 **기록별 비율의 평균**을 모두 저장해 빠른 맥박 기록의 비중을 구별한다. 클래스/1AVB/IVCD 집단은 서로 겹친다.
- 포함률은 시간 범위의 지표이며 100 Hz 입력이 파형의 세부 형태를 충분히 보존하는지까지 검증하지 않는다.

기본 window 외에 `pre_long [-500,+500] ms`, `post_long [-300,+700] ms`를 **coverage 계산만** 비교한다. 같은 원래 token을 유지하고 더 긴 window의 경계는 10초 기록 범위로 clip한다. 새 입력으로 모델을 추론하거나 재학습하지 않으므로 성능 개선 실험은 아니다. Annotation의 waveform 소실, QRS 오검출, 위상 관계 소실의 인과를 이 측정 하나로 확정하지 않는다.

`inspect_errors.py`는 sklearn이 있는 환경에서 기존 모델의 CD 하위군 ranking, P 포함률별 오류, 동시 CD 코드별 오류와 23개 subclass의 train/val 표본 수를 저장하고 실제 raw Lead II 예시를 그린다. 새 예측이나 학습은 하지 않는다. 실제 결과와 다음 결정은 [FINDINGS.md](FINDINGS.md)에 정리했다.
