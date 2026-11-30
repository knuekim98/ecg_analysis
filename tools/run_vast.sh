#!/usr/bin/env bash
# Called by start_vast.py on a CUDA-enabled PyTorch instance.
set -euo pipefail
if [[ -f /venv/main/bin/activate ]]; then
    source /venv/main/bin/activate
fi
revision="${1:?Expected the local Git commit}"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || exit 2
mkdir -p /workspace/ecg_checkpoints/active/masked_pretraining
# Keep the same lock in the detached training process, preventing duplicate jobs.
exec 9>/workspace/ecg_transfer/study.lock
flock -n 9 || { echo 'An ECG setup/training job is already running.'; exit 1; }

repo=/workspace/ecg_analysis
if [[ ! -d "$repo" ]]; then
    git clone https://github.com/knuekim98/ecg_analysis.git "$repo"
fi
cd "$repo"
if [[ -n "$(git status --porcelain)" ]]; then
    echo 'Remote repository has local changes; preserve them before running setup.'
    exit 1
fi
git fetch origin
git checkout --detach "$revision"
python -m pip install wfdb pandas numpy scikit-learn tqdm matplotlib
python -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"

# A new input directory avoids replacing a cache used by another study.
run_id=$(date -u +%Y%m%dT%H%M%SZ)
data_dir="/workspace/ecg_data/$run_id"
output_dir="/workspace/ecg_checkpoints/active/masked_pretraining/$run_id"
mkdir "$output_dir"
mkdir -p "$data_dir"
tar -xzf /workspace/ecg_transfer/ecg_transfer.tar.gz -C "$data_dir"
python -m pip freeze > "$output_dir/packages.txt"
printf '%s\n' "$revision" > "$output_dir/source_commit.txt"

# nohup plus redirected stdin/stdout keeps the job alive after SSH disconnects.
nohup bash -c '
    set +e
    python -u experiments/active/masked_pretraining/run.py \
        --data-dir "$1/ptb-xl/1.0.3" --cache-dir "$1/cache" \
        --output-dir "$2" --num-workers 2
    status=$?
    printf "%s\n" "$status" > "$2/exit_code.txt"
    exit "$status"
' ecg-study "$data_dir" "$output_dir" > "$output_dir/console.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$output_dir/launcher.pid"
echo "Started background study PID $!."
echo "Results: $output_dir"
echo "Monitor: tail -f $output_dir/console.log"
echo 'Completion: exit_code.txt = 0 means all training and evaluations succeeded.'
