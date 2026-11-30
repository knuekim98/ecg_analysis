# 파일 시스템 정리 기록

2026-11-30. 모델 구조, 학습 조건, 저장 weight와 캐시는 변경하지 않았다. Python import와 CLI/Colab/분석 경로를 새 레이아웃으로 연결했다.

## 주요 경로 대응

| 이전 | 현재 |
| --- | --- |
| `baseline/*.py` | `ecg/baseline/` |
| `approach_a/` 공통 코드 | `ecg/beat/` |
| `approach_a/` 실험별 코드·노트북·문서 | `experiments/reference/`, `experiments/archive/`, `experiments/active/`의 해당 실험 |
| `approach_b/` | `experiments/archive/lead_geometry/` |
| `context_analysis/` | `experiments/reference/context_windows/` |
| `research/` 분석 원본 | `outputs/reference/` 또는 `outputs/archive/` |
| `checkpoints/approach_a/` 기준 모델 | `checkpoints/reference/beat_models/` |
| `checkpoints/approach_a/consistency_colab/` | `checkpoints/reference/crop_consistency/` |
| `checkpoints/approach_a/lr_study/` | `checkpoints/archive/lr_schedule/` |
| `checkpoints/approach_a/temporal_scale_colab/` | `checkpoints/archive/temporal_scale/` |
| `checkpoints/approach_a/readout_colab/` | `checkpoints/archive/coarse_readout/` |
| `checkpoints/approach_a/pretrain_colab/` (학습 예정) | `checkpoints/active/masked_pretraining/` |
| `checkpoints/approach_b/` 초기 실험 | `checkpoints/archive/lead_geometry/stage1_2/` |
| `checkpoints/approach_b/stage3/`, `stage4/` | `checkpoints/archive/lead_geometry/stage3_temporal/`, `stage4_contrast/` |

소스·문서·노트북의 파일별 대응은 [FILE_MAP.json](FILE_MAP.json)에 있다. Checkpoint의 파일별 대응과 이동 전후 SHA-256은 로컬 `checkpoints/_maintenance/layout_migration.json`에 있다. 전체 weight 목록은 [CHECKPOINTS.md](CHECKPOINTS.md)에서 찾는다.

## 보존과 제거

- **456개 checkpoint 관련 파일, weight 40개를 보존**했다. `.pt`뿐 아니라 예측, metrics, alignment, run/environment 메타데이터, 과거 비교표를 함께 이동했다. 이동 후 SHA-256이 모두 일치했다.
- 기존 checkpoint 파일명과 모델 이름은 유지했다. 과거 `run.json`, `environment.json` 내부 경로와 git commit도 당시 실행 기록이므로 고치지 않았다. 현재 위치는 목록/이전 기록으로 찾는다.
- `temporal_scale_local`에는 weight 없이 `environment.json` 하나만 있었다. 환경 내용은 이전 기록에 남기고 빈 CPU 실험 폴더를 제거했다. 실제 학습한 CPU 모델을 지운 것이 아니다.
- 소스 이동 뒤의 `__pycache__`와 빈 옛 폴더는 제거했다. 데이터 및 raw/QRS cache는 이동·재생성하지 않았다.
- 중복된 선택 weight도 서로 다른 학습 실행의 결과이므로 삭제하지 않았다. `archive`라는 분류는 현재 채택하지 않았다는 뜻이며, 재현 가능한 증거는 계속 유지한다.

## Drive에도 적용

실제 Drive 파일은 이번 로컬 작업에서 이동하지 않았다. [Colab 이전 노트북](../tools/colab_migrate_checkpoints.ipynb)은 Drive를 mount한 뒤 같은 스크립트로 **기존 폴더 안의 파일을 이동**한다. 원본 ECG 복사는 없다.

```bash
# 목록 확인만
python tools/migrate_checkpoints.py --root /content/drive/MyDrive/ecg_checkpoints
# 이동 및 SHA-256 검증
python tools/migrate_checkpoints.py --root /content/drive/MyDrive/ecg_checkpoints --apply
```

대상이 이미 있으면 덮어쓰지 않고 중단한다. 성공 후 재실행은 변경 없이 끝난다. CPU 폴더에 환경 파일 외의 자료가 있으면 삭제하지 않는다. 예기치 않은 중단이 있었다면 이전 로그와 현재 폴더를 먼저 확인한다.

## 앞으로의 규칙

실험의 code/README/notebook은 `experiments/<상태>/<주제>/`, 학습 묶음은 `checkpoints/<상태>/<주제>/`, 상세 분석은 `outputs/<상태>/<주제>/`에 둔다. 상태는 `active`, `reference`, `archive`다. 실행 환경은 파일명 대신 메타데이터에 기록한다. 채택 여부가 결정되면 실험 전체를 옮기고 목록을 갱신한다.

Git에는 코드, 노트북, 해석 문서와 선별한 보고 그림·지표 목록을 둔다. 데이터·weight·record별 예측과 재생성 가능한 분석 출력은 별도로 보관한다. `outputs/`도 Git 제외 대상이다.

## 정리 후 검증

- 테스트 83개 통과: 모델·전처리·padding/seed·노트북 실행 명령과 checkpoint 이동의 충돌/경로 이탈/반복 실행 검증을 포함한다. 실제 optimizer update를 하는 모델 학습은 실행하지 않았다.
- Python 100개 파일 및 Colab 노트북 16개 문법, CLI 38개의 `--help`, Markdown 상대 링크를 확인했다.
- Checkpoint 관련 456개 파일과 이동한 분석 원본 175개 파일의 SHA-256을 확인했다. 소스·문서·노트북은 경로가 바뀌므로 별도 목록으로 추적했다.
- Beat mean-jitter와 two-view JS를 새 모듈에서 불러와 각 fold-9 2,146개를 재추론했다. 기존 export와의 최대 확률 오차는 각각 `8.59e-7`, `5.35e-7`이었다. Split/ECG ID/label도 일치했다.
- 실제 Drive 이동과 GPU 학습은 실행하지 않았다. Drive용 스크립트는 임시 checkpoint 폴더로 검증했고, 실행 노트북을 제공한다. 로컬 상세 검증 로그는 `outputs/_maintenance/`에 있다.
