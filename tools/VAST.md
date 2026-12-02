# Vast.ai에서 자동 전송·학습

## 최종 ensemble 연구

```powershell
python tools/start_vast.py --study ensemble       # 고정 44회: folds1–8 OOF 및 fold9 확인용
python tools/start_vast.py --action status
python tools/start_vast.py --action fetch --sftp  # 완료 후 원본 SHA와 대조하여 회수
python tools/start_vast.py --action fetch --parallel  # 단일 연결이 불안정하면 검증된 조각별 재개
```

회수 후 `experiments/active/ensemble_selection/analyze_oof.py --checkpoint-dir <회수경로>`를 먼저 실행한다. 생성된 `OOF_DECISION.json`을 커밋한 다음 같은 인자로 `confirm.py`를 실행한다. Fold9 확인 전에 결합 방법을 고정하기 위한 순서다.

`FINAL_RECIPE.json`을 커밋하고 push한 뒤 `python tools/start_vast.py --study ensemble-final`을 실행하면 선택한 계열과 EMA 참고 모델을 folds1–9에서 재학습한다. 이 작업은 새로운 검증 점수를 생성하지 않는다. 회수한 최종 bundle은 `verify_final.py --bundle <회수경로>`로 GPU/CPU 추론을 대조한다. 상세 규칙은 [ensemble 연구 문서](../experiments/active/ensemble_selection/README.md)를 따른다. 두 작업 모두 fold10을 사용하지 않는다.

## 현재 인스턴스 반복 사용

접속 설정은 로컬 `.ssh/vast.json`에 저장했다. 이 파일과 개인키는 Git에서 제외한다.

```json
{
  "host": "38.34.175.110",
  "port": 45163,
  "user": "root",
  "identity": ".ssh/id_ed25519",
  "data_dir": "/workspace/ecg_data/20261130T154857Z"
}
```

프로젝트 루트에서 다음 명령만 사용하면 된다.

```powershell
python tools/start_vast.py --study template  # control / mean / median 새 실험 시작
python tools/start_vast.py --action status   # 마지막 실행의 종료 코드와 최근 tqdm/로그
python tools/start_vast.py --action fetch    # 완료된 마지막 실행을 로컬로 받고 SHA-256 검증
python tools/start_vast.py --action fetch --run-dir /workspace/ecg_checkpoints/active/STUDY/RUN_ID
```

`--study pretrain`은 기존 사전학습 대조를 새로 실행한다. `run`은 실제 유료 학습을 시작하므로 상태 확인에는 `--action status`를 쓴다. 서버의 기존 데이터 캐시를 재사용해 데이터 압축·업로드를 생략한다. 서버 코드의 미저장 노트북 수정은 보존하고, 각 실험은 `/workspace/ecg_runs/<UTC 실행시각>`의 별도 Git worktree에서 실행한다. 커밋과 push가 먼저 필요하다.

실행 기록은 `outputs/_transfer/vast_last_run.json`에 저장한다. `status`/`fetch`는 이 기록의 마지막 작업을 대상으로 하며 연결 대상이 다르면 중단한다. `fetch`는 종료 코드 파일이 생긴 작업만 **한 개의 gzip tar 묶음으로 SSH 전송**하고, 모든 파일 목록과 SHA-256을 원격 원본과 대조한 뒤 `checkpoints/active/<실험>/<UTC 실행시각>/`로 옮긴다. 이미 있는 결과는 덮어쓰지 않는다. 실패한 작업도 로그 진단을 위해 받을 수 있으므로 종료 코드 `0`을 확인한다.

이전 작업을 회수하면서 다음 작업을 학습할 때는 `--run-dir`로 승인된 인스턴스의 실제 결과 경로를 지정한다. 이 옵션은 status/fetch에만 적용한다. Native SSH archive 전송을 기본으로 사용한다. `--sftp`는 대체 경로이며 연결 환경에 따라 더 느리거나 중단될 수 있다. 어느 경로든 SHA 검증은 동일하다.

`--parallel`은 네 개의 SSH 연결로1 MiB 조각을 받는다. 조각별 SHA·전체 archive SHA·해제 후 전체 파일 SHA를 모두 확인하며, 실패해도 검증된 조각은 재사용한다. 네트워크 상태에 따라 속도 개선은 달라지지만 연결이 끊겼을 때 전체 전송을 처음부터 반복하는 일을 줄인다. 새 공개 HTTP 포트나 host-key 확인 해제는 사용하지 않는다.

새 인스턴스로 바꾸면 host/port/key를 갱신하고 `data_dir` 항목을 제거하여 최초 데이터 전송을 다시 한다. 같은 서버의 새 실험에도 캐시는 그대로 재사용한다. 이 도구는 인스턴스를 중지·삭제하지 않는다.

## 최초 전송과 수동 접속

Colab의 Google Drive mount 대신 **로컬 packed cache를 서버 디스크로 복사**한다. 기존 학습 코드는 그대로 사용한다. CUDA PyTorch가 설치된 Linux 인스턴스, SSH 접속, 서버의 `git`·`flock`·`nohup`이 필요하다.

Vast 기본 이미지의 `/venv/main`이 있으면 자동 접속에서도 명시적으로 활성화한다. 프로젝트의 `./.ssh/id_ed25519` 키를 사용하는 현재 접속 명령은 다음과 같다. 개인키는 전송하지 않는다.

```powershell
python tools/start_vast.py --host 38.34.175.110 --port 45163 --identity ./.ssh/id_ed25519
```

## 접속 정보

Vast.ai의 Connect/SSH 화면에 나오는 명령의 호스트·외부 포트를 사용한다. `38.34.175.110:45187 → 10100/tcp`만으로는 SSH 서비스인지 알 수 없다. **10100이 SSH로 설정된 것이 확인되지 않았다면 45187을 SSH 포트로 사용하지 않는다.** Jupyter 주소와 SSH 주소는 다를 수 있다.

[Vast 공식 SSH 안내](https://docs.vast.ai/guides/instances/connect/ssh)에 따라 인스턴스의 SSH 아이콘에서 명령을 확인한다. 기존 인스턴스에 키를 추가할 때는 계정 전체 설정만 바꾸지 말고 해당 인스턴스의 SSH 설정을 사용한다. Direct SSH가 제공되면 약 1GB 전송에는 이를 우선한다.

로컬 OpenSSH를 설치하고, 해당 인스턴스에 공개키를 등록한다. 개인키는 로컬에만 둔다. 처음 연결할 때 표시되는 서버 host key는 Vast 접속 정보와 확인하여 승인한다. 스크립트는 host-key 검증을 끄지 않는다.

## 실행

프로젝트 루트 PowerShell에서 아래 `SSH_PORT`를 실제 SSH 포트로 바꾼다. 기본 호스트는 `38.34.175.110`, 사용자는 `root`다.

```powershell
python tools/start_vast.py --port SSH_PORT
# SSH 화면의 주소가 다르거나 별도 키를 사용하는 경우:
python tools/start_vast.py --host SSH_HOST --port SSH_PORT --identity "$env:USERPROFILE/.ssh/id_ed25519"
```

이 명령은 **실제 유료 인스턴스에서 학습을 시작**한다. SSH/GPU를 먼저 확인하고, metadata 두 파일과 기존 raw-cache NPY/JSON·QRS JSON만 gzip으로 압축해 보낸다. 업로드 시 scp 진행률, 실행 후 로그 위치를 표시한다. 개인키·원본 ECG 수만 개·과거 checkpoint는 업로드하지 않는다.

서버는 로컬 **현재 commit**을 fetch하고 별도 worktree에 checkout하므로 해당 commit을 먼저 GitHub에 push해야 한다. 커밋하지 않은 코드 변경은 전달되지 않는다. 로컬 Python은 표준 라이브러리만 사용하며, 서버는 기존 PyTorch 설치본을 유지한다.

사전학습 → random control → pretrained fine-tuning → validation/offset 평가를 기존 설정(batch 128, seed 42, worker 2)으로 실행한다. 결과는 다음 경로에 실행별로 보관한다.

```text
/workspace/ecg_checkpoints/active/masked_pretraining/<UTC 실행시각>/
```

SSH가 끊겨도 학습은 계속된다. 같은 자동화 스크립트로 중복 실행하면 lock으로 차단한다. 인스턴스 자체가 중지·삭제되면 학습은 중단된다. **재실행은 새 실험이며 epoch 중간 resume는 지원하지 않는다.**

## 진행 확인·결과 받기

SSH로 연결해 실행 시 출력된 명령을 사용한다.

```bash
tail -f /workspace/ecg_checkpoints/active/masked_pretraining/RUN_ID/console.log
```

`Ctrl+C`는 로그 보기만 종료한다. `exit_code.txt`가 없으면 아직 실행 중이거나 비정상 중단된 상태다. `0`이면 전체 완료, 다른 값이면 로그를 확인한다. 시작 메시지는 학습 완료를 뜻하지 않는다.

로컬 PowerShell에서 `SSH_PORT`, `SSH_HOST`, `RUN_ID`를 실제 값으로 바꾼다. 필요하면 scp에도 `-i 개인키경로`를 추가한다.

```powershell
New-Item -ItemType Directory -Force ./checkpoints/active/masked_pretraining | Out-Null
scp -P SSH_PORT -r root@SSH_HOST:/workspace/ecg_checkpoints/active/masked_pretraining/RUN_ID ./checkpoints/active/masked_pretraining/
```

결과 폴더 전체를 받은 뒤 인스턴스를 정리한다. 스크립트는 인스턴스를 자동 삭제하거나 결제 설정을 바꾸지 않는다. 로컬 전송 묶음은 Git 제외 경로 `outputs/_transfer/`에 남는다.
## 내부 fold-8 대조와 fold-9 확인

EMA 3-seed 확인은 `python tools/start_vast.py --study ema-repro --reference-dir /workspace/ecg_checkpoints/active/weight_averaging/20261130T220335Z`로 실행한다. 원본 seed 42를 hash 검증해 재사용하고 seed 43/44의 공유 학습 경로만 추가한다. [설계](../experiments/active/weight_averaging/REPRO_PROTOCOL.md)를 따른다.

후속 fold-9 확인 + 내부 decay 3-seed는 `python tools/start_vast.py --study ema-followup`으로 한 묶음에 실행한다. [고정 설계](../experiments/active/weight_averaging/FOLLOWUP_PROTOCOL.md)에 따라 `confirmation/`은 fold 9/seed 42/0.99, `decay/seed42|43|44/`는 fold 8/0.9·0.99·0.999다. 학습 경로 4개가 checkpoint 14개를 만들므로 공유 시간을 중복 합산하지 않는다. 단일 0.99 fold-9 대조만 재현할 때는 `--study ema --validation-fold 9`를 사용한다. 과거 `ema-repro`의 source 고정 재현은 당시 commit `528fa3f`에서 실행한다.

Windows SSH 스트리밍이 끊기거나 매우 느리면 `python tools/start_vast.py --action fetch --sftp`로 서버에서 만든 압축 파일 하나를 내려받는다. 로컬 `paramiko`가 필요하며 없으면 `python -m pip install paramiko`로 설치한다. 기존 known-host 검증, 전체 SHA-256 대조, 경로 검사와 덮어쓰기 방지는 동일하게 적용한다. 원격 학습 환경에는 이 의존성이 필요 없다.

SFTP 전송이 중단되면 같은 명령을 다시 실행한다. 로컬에 받은 부분과 서버 아카이브의 같은 길이 부분을 SHA-256으로 대조해 일치할 때만 이어받는다. 일치하지 않으면 처음부터 받으며, 완료 후에는 기존 전체 파일 목록·SHA 검증을 거친다. 이미 검증해 `checkpoints`로 옮긴 결과는 덮어쓰지 않는다.

5-superclass 조합 기여 대조는 `python tools/start_vast.py --study balance`로 실행한다. [고정 설계](../experiments/active/class_balance/README.md)의 fold 8/seed 42 두 조건이며, 원래 JS와 bounded-combination BCE + JS를 비교한다. 결과는 `checkpoints/active/class_balance/<UTC run>/`이고, 다운로드 뒤 `python experiments/active/class_balance/analyze.py --checkpoint-dir checkpoints/active/class_balance/RUN_ID`로 CPU 재추론·robustness·조합 오류와 진행 기준을 분석한다. EMA·fold 9/10을 함께 실행하지 않는다.

Online/EMA 대조는 `python tools/start_vast.py --study ema`로 실행한다. [사전 설계](../experiments/active/weight_averaging/README.md)에 따라 fold 8에서 **한 번의 학습**이 두 checkpoint를 생성한다. 결과는 `checkpoints/active/weight_averaging/<UTC run>/`으로 받는다. 공유 `training_seconds`를 두 번 합산하지 않는다.

고정 ranking 0.1의 3-seed 확인은 `python tools/start_vast.py --study rank-repro --reference-dir /workspace/ecg_checkpoints/active/ranking_loss/20261130T205120Z`로 실행한다. 기존 seed42 묶음을 검증해 재사용하고 seed43/44만 새로 학습한다. [사전 설계](../experiments/active/ranking_loss/REPRO_PROTOCOL.md)의 고정 recipe를 따른다.

Ranking loss 대조는 `python tools/start_vast.py --study rank`로 실행한다. 기본 내부 fold 8이며 사전 기준 통과 시에만 `--validation-fold 9`를 붙인다. [설계와 명령](../experiments/active/ranking_loss/README.md)에 따라 동일 캐시와 실행·다운로드 방식을 사용한다.

`python tools/start_vast.py --study quant`는 folds 1–7 학습/fold 8 검증의 real-feature 대 zero-vector 비교를 실행한다. 결과는 `checkpoints/active/quantitative_features/<UTC run>/`에 받는다. 기존 waveform cache를 재사용하고 작은 정량 특징 cache만 추가한다. [사전 설계](../experiments/active/quantitative_features/README.md)를 따른다. `--action status`와 `--action fetch`는 마지막 실행의 receipt를 사용한다.

내부 기준 통과 후의 folds 1–8 학습/fold 9 확인은 `--study quant --validation-fold 9`로 실행한다. 두 단계는 별도의 UTC 결과 폴더와 split metadata를 가지며 이전 모델을 덮어쓰지 않는다. 이번 두 단계의 실행은 완료됐으며 [결과](../experiments/active/quantitative_features/RESULTS.md)에 기록했다.
