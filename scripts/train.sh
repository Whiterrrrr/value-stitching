#!/usr/bin/env bash
# VAST, arXiv:2606.21136v2, Appendix E.2 (Tables 3 and 4).
set -euo pipefail

usage() {
    echo "Usage: bash scripts/train.sh [--dry-run] DOMAIN TASK_ID [SEED]" >&2
    exit 2
}

dry_run=false
if [[ ${1:-} == --dry-run ]]; then
    dry_run=true
    shift
fi
[[ $# -ge 2 && $# -le 3 ]] || usage
domain=$1
task=$2
seed=${3-0}
[[ $task =~ ^[1-5]$ && $seed =~ ^[0-9]+$ ]] || usage

# Table 4: K, beta, N_rej, gamma, lambda.
case "$domain" in
    scene-play)             params="50 0.03   4 0.995 0.25" ;;
    cube-single-play)       params="50 0.08   4 0.99  0.5"  ;;
    cube-double-play)       params="50 0.08   4 0.99  0.5"  ;;
    puzzle-4x4-play)        params="10 0.01  16 0.995 0.5"  ;;
    antmaze-large-navigate) params="50 0.05   4 0.995 0.5"  ;;
    antmaze-giant-navigate) params="50 0.05   4 0.995 0.5"  ;;
    cube-triple-play)       params="25 0.001  4 0.999 0.5"  ;;
    cube-quadruple-play)    params="10 0.001 16 0.999 0.1"  ;;
    puzzle-4x5-play)        params="10 0.005 32 0.995 0.5"  ;;
    puzzle-4x6-play)        params="10 0.005 32 0.995 0.5"  ;;
    *) echo "Unknown domain: $domain" >&2; usage ;;
esac
read -r horizon beta samples discount comp_coef <<< "$params"
if [[ $domain == puzzle-4x4-play && ( $task == 2 || $task == 5 ) ]]; then
    samples=4
fi

# Table 3: goal sampling and target critic aggregation.
q_agg=mean
if [[ $domain == antmaze-giant-navigate ]]; then
    q_agg=min
fi
if [[ $domain == antmaze-* ]]; then
    goals=(0.0 1.0 0.0)
else
    goals=(0.1 0.8 0.1)
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
data_dir=${DATASET_DIR:-"$HOME/.ogbench/data"}
cmd=(
    python main.py
    "--env_name=$domain-singletask-task$task-v0"
    "--dataset_dir=$data_dir"
    "--seed=$seed"
    --project_name=VAST
    "--run_group=$domain"
    "--agent_name=vast-task$task-seed$seed"
    --offline_steps=1000000
    --eval_episodes=50
    --agent=agents/vast.py
    --agent.lr=0.0003
    --agent.batch_size=512
    --agent.tau=0.005
    --agent.flow_steps=10
    --agent.grad_clip=1.0
    --agent.expectile=0.9
    --agent.layer_norm=True
    "--agent.max_horizon=$horizon"
    "--agent.scale=$beta"
    "--agent.num_samples=$samples"
    "--agent.discount=$discount"
    "--agent.comp_coef=$comp_coef"
    "--agent.q_agg=$q_agg"
    "--agent.low_actor_p_curgoal=${goals[0]}"
    "--agent.low_actor_p_trajgoal=${goals[1]}"
    "--agent.low_actor_p_randomgoal=${goals[2]}"
)

if $dry_run; then
    printf '%q' "${cmd[0]}"
    printf ' %q' "${cmd[@]:1}"
    printf '\n'
    exit 0
fi

# main.py enumerates local files before OGBench can download a missing dataset.
if [[ ! -f "$data_dir/$domain-v0.npz" || ! -f "$data_dir/$domain-v0-val.npz" ]]; then
    python -c 'import ogbench, sys; ogbench.download_datasets([sys.argv[1]], sys.argv[2])' \
        "$domain-v0" "$data_dir"
fi
exec "${cmd[@]}"
