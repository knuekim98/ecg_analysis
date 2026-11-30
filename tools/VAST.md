# Vast.ai에서 자동 전송·학습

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

서버는 로컬 **현재 commit**을 fetch/checkout하므로 해당 commit을 먼저 GitHub에 push해야 한다. 커밋하지 않은 코드 변경은 전달되지 않는다. 로컬 Python은 표준 라이브러리만 사용하며, 서버는 기존 PyTorch 설치본을 유지한다.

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
