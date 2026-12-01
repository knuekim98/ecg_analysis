#!/usr/bin/env bash
# Called by start_vast.py on a CUDA-enabled PyTorch instance.
set -euo pipefail
if [[ -f /venv/main/bin/activate ]]; then
    source /venv/main/bin/activate
fi
revision="${1:?Expected the local Git commit}"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || exit 2
run_script=run.py
case "${2:-pretrain}" in
    pretrain) study=masked_pretraining ;;
    template) study=template_morphology ;;
    quant) study=quantitative_features ;;
    rank) study=ranking_loss ;;
    rank-repro) study=ranking_loss; run_script=repeat.py ;;
    ema) study=weight_averaging ;;
    ema-repro) study=weight_averaging; run_script=repeat.py ;;
    ema-followup) study=weight_averaging; run_script=followup.py ;;
    balance) study=class_balance ;;
    head) study=nonlinear_readout ;;
    context) study=extended_context ;;
    combo) study=residual_ema ;;
    combo-repro) study=residual_ema; run_script=repeat.py ;;
    alias) study=anti_alias ;;
    depth) study=encoder_depth ;;
    select) study=checkpoint_selection ;;
    select-repro) study=checkpoint_selection; run_script=repeat_selection.py ;;
    hz) study=input_resolution ;;
    width) study=encoder_capacity ;;
    grid) study=sampling_grid ;;
    global) study=global_architectures ;;
    norm) study=normalization_context ;;
    recurrent) study=recurrent_replication ;;
    finalize) study=candidate_finalization ;;
    ensemble) study=ensemble_selection ;;
    ensemble-final) study=ensemble_selection; run_script=finalize.py ;;
    asl) study=asymmetric_loss ;;
    ssl) study=latent_pretraining ;;
    wander) study=baseline_wander ;;
    noise) study=signal_noise ;;
    noise-repro) study=signal_noise; run_script=repeat.py ;;
    sam) study=sharpness ;;
    curve) study=data_scaling ;;
    confidence) study=annotation_weighting ;;
    experts) study=morphology_experts ;;
    mix) study=representation_mixup ;;
    pool) study=pooling_shrinkage ;;
    pool-repro) study=pooling_shrinkage; run_script=repeat.py ;;
    external) study=external_pretraining ;;
    adapt) study=external_adaptation ;;
    *) echo 'Unknown study'; exit 2 ;;
esac
reuse_data="${3:-}"
validation_fold="${4:-8}"
[[ "$validation_fold" =~ ^[89]$ ]] || exit 2
reference_dir="${5:-}"
if [[ "$run_script" == repeat.py ]]; then
    [[ "$validation_fold" == 8 && "$reference_dir" =~ ^/workspace/ecg_checkpoints/active/$study/[0-9]{8}T[0-9]{6}Z$ ]] || exit 2
    test -d "$reference_dir"
fi
if [[ "$study" == external_adaptation ]]; then
    [[ "$validation_fold" == 8 && "$reference_dir" =~ ^/workspace/ecg_checkpoints/active/external_pretraining/[0-9]{8}T[0-9]{6}Z$ ]] || exit 2
    test -f "$reference_dir/run.json"
fi
if [[ "$study" == recurrent_replication ]]; then
    [[ "$validation_fold" == 8 && "$reference_dir" =~ ^/workspace/ecg_checkpoints/active/global_architectures/[0-9]{8}T[0-9]{6}Z$ ]] || exit 2
    test -f "$reference_dir/selected_by_bce.csv"
fi
mkdir -p "/workspace/ecg_checkpoints/active/$study"
# Keep the same lock in the detached training process, preventing duplicate jobs.
exec 9>/workspace/ecg_transfer/study.lock
flock -n 9 || { echo 'An ECG setup/training job is already running.'; exit 1; }

repo=/workspace/ecg_analysis
if [[ ! -d "$repo" ]]; then
    git clone https://github.com/knuekim98/ecg_analysis.git "$repo"
fi
git -C "$repo" fetch origin
# Preserve edits/notebooks in the interactive checkout. Each job gets fixed source.
run_id=$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p /workspace/ecg_runs
git -C "$repo" worktree add --detach "/workspace/ecg_runs/$run_id" "$revision"
cd "/workspace/ecg_runs/$run_id"
python -m pip install wfdb pandas numpy scikit-learn tqdm matplotlib
if [[ "$study" == external_pretraining || "$study" == external_adaptation ]]; then python -m pip install einops==0.8.1; fi
python -c "import torch; assert torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0))"

# A new input directory avoids replacing a cache used by another study.
data_dir="${reuse_data:-/workspace/ecg_data/$run_id}"
output_dir="/workspace/ecg_checkpoints/active/$study/$run_id"
mkdir "$output_dir"
if [[ -z "$reuse_data" ]]; then
    mkdir -p "$data_dir"
    tar -xzf /workspace/ecg_transfer/ecg_transfer.tar.gz -C "$data_dir"
fi
for file in ptb-xl/1.0.3/ptbxl_database.csv ptb-xl/1.0.3/scp_statements.csv cache/ptbxl_100hz_raw_mv_v1.npy cache/ptbxl_100hz_raw_mv_v1.json cache/ptbxl_qrs500_consensus_v1.json; do
    test -f "$data_dir/$file" || { echo "Missing $data_dir/$file"; exit 1; }
done
python -m pip freeze > "$output_dir/packages.txt"
printf '%s\n' "$revision" > "$output_dir/source_commit.txt"

# nohup plus redirected stdin/stdout keeps the job alive after SSH disconnects.
nohup bash -c '
    set +e
    fold_args=()
    if [[ "$3" == quantitative_features || "$3" == ranking_loss || "$3" == weight_averaging ]]; then fold_args=(--validation-fold "$4"); fi
    if [[ "$5" == repeat.py ]]; then fold_args=(--reference-dir "$6"); fi
    if [[ "$3" == external_adaptation || "$3" == recurrent_replication ]]; then fold_args=(--reference-dir "$6"); fi
    if [[ "$5" == followup.py ]]; then fold_args=(); fi
    script="$5"
    if [[ "$5" == repeat_selection.py ]]; then script=repeat.py; fi
    python -u "experiments/active/$3/$script" \
        --data-dir "$1/ptb-xl/1.0.3" --cache-dir "$1/cache" \
        --output-dir "$2" --num-workers 2 "${fold_args[@]}"
    status=$?
    printf "%s\n" "$status" > "$2/exit_code.txt"
    exit "$status"
' ecg-study "$data_dir" "$output_dir" "$study" "$validation_fold" "$run_script" "$reference_dir" > "$output_dir/console.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$output_dir/launcher.pid"
echo "Started background study PID $!."
echo "Results: $output_dir"
echo "Monitor: tail -f $output_dir/console.log"
echo 'Completion: exit_code.txt = 0 means all training and evaluations succeeded.'
echo "ECG_RUN_DIR=$output_dir"
