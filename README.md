<div align="center">

# [Horizon Adaptive Offline Policy Learning via <br>Value Stitching](https://arxiv.org/abs/2606.21136v2)
## [Paper (arXiv v2)](https://arxiv.org/abs/2606.21136v2) &emsp;[Project Page](https://whiterrrrr.github.io/value-stitching/)
<img src="assets/value-stitching.png" width="100%">
</div>

This repository contains the official implementation of ***VAST*** (*Horizon Adaptive Offline Policy Learning via <u>**VA**</u>lue <u>**ST**</u>itching*) designed for long-horizon, complex offline RL tasks.

## Overview

Traditional TD-based value learning relies on fixed-step backups, however, often fail to capture the complex temporal structure of long-horizon, multi-stage tasks. *VAST* overcomes this limitation by coupling value optimization with
- a future-conditioned **auxiliary value function**,
- a **stitching policy** that optimally selects the reward maximizing future.

*VAST* enables direct estimation and compositional *"stitching"* of variable-length returns grounded in actionable sub-goal states, providing an accurate and greedily exploitable value-supervision signal for offline policy optimization.

## Setup

### Requirements

The pinned stack in `requirements.txt` includes JAX 0.4.28 with the CUDA 12 plugins, MuJoCo, OGBench, and Weights & Biases. Install it with:

```bash
pip install -r requirements.txt
```

### Reproducing the paper (arXiv v2)

The scripts and hyperparameter table below follow **[arXiv v2, Appendix E.2, Tables 3 and 4](https://arxiv.org/pdf/2606.21136v2#page=22)** (October 11, 2026). Some settings changed since v1. For the compositional weight λ, follow Table 4: use 0.25 for `scene-play`, 0.1 for `cube-quadruple-play`, and 0.5 elsewhere. The fixed value of 0.5 mentioned in E.1 applies only to the remaining domains.

Run the Bash scripts from the repository root. [`train.sh`](scripts/train.sh) accepts a domain from the table below, a task ID (1–5), and an optional seed (default 0). [`train_all.sh`](scripts/train_all.sh) runs all 50 tasks sequentially for each supplied seed.

```bash
# Preview commands without downloading data, starting training, or logging to W&B.
bash scripts/train.sh --dry-run cube-double-play 1 0
bash scripts/train_all.sh --dry-run 0
```

For training, sign in to Weights & Biases. The scripts use `~/.ogbench/data` by default and download missing training and validation files through OGBench. Set `DATASET_DIR` to use another directory.

```bash
wandb login
# Optional: export DATASET_DIR=/path/to/ogbench/data

# One task, seed 0
bash scripts/train.sh cube-double-play 1 0
```

Each run trains for 1,000,000 updates. For the main results, average the success rates at 1,000,000 updates across eight seeds, with 50 evaluation episodes per seed. The paper specifies the seed count. The IDs 0–7 below are an example.

```bash
# Choose one of these sweeps.
bash scripts/train_all.sh 0         # 50 runs
bash scripts/train_all.sh {0..7}    # 400 runs
```

Checkpoints and flags are saved under `exp/VAST/<domain>/vast-task<id>-seed<seed>/`. Repeating the same task and seed reuses that directory.

#### Hyperparameters

The scripts set K, β, N_rej, γ, and λ through `--agent.max_horizon`, `--agent.scale`, `--agent.num_samples`, `--agent.discount`, and `--agent.comp_coef`, respectively. Clip Q controls target critic aggregation (`--agent.q_agg=min` for AntMaze Giant and `mean` elsewhere). The three subgoal probabilities correspond to `low_actor_p_curgoal`, `low_actor_p_trajgoal`, and `low_actor_p_randomgoal`.

Table 3 uses Adam with learning rate 3e-4, batch size 512, soft update factor 0.005 (`--agent.tau`), 10 flow steps, gradient norm clipping at 1, and expectile 0.9 (`--agent.expectile`). The [agent](agents/vast.py) and [network](utils/networks.py) defaults provide four 512-unit hidden layers, GELU, and LayerNorm.

<details>
<summary>Equivalent main.py example for cube-double-play, task 1 (with data already available)</summary>

```bash
python main.py --seed=0 \
    --env_name=cube-double-play-singletask-task1-v0 \
    --run_group=cube-double-play \
    --dataset_dir=/path/to/ogbench/data \
    --agent_name=vast-task1-seed0 \
    --project_name=VAST \
    --agent=agents/vast.py \
    --agent.discount=0.99 \
    --agent.comp_coef=0.5 \
    --agent.max_horizon=50 \
    --agent.scale=0.08 \
    --agent.num_samples=4 \
    --agent.q_agg=mean \
    --agent.low_actor_p_curgoal=0.1 \
    --agent.low_actor_p_trajgoal=0.8 \
    --agent.low_actor_p_randomgoal=0.1
```

</details>

<details>
<summary><b>Hyperparameters by domain</b></summary>

| Domain | `K` | `β` | `N_rej` | `γ` | `λ` | Clip Q | Subgoal `[p_cur, p_traj, p_rand]` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `scene-play` | 50 | 0.03 | 4 | 0.995 | 0.25 | false | 0.1, 0.8, 0.1 |
| `cube-single-play` | 50 | 0.08 | 4 | 0.99 | 0.5 | false | 0.1, 0.8, 0.1 |
| `cube-double-play` | 50 | 0.08 | 4 | 0.99 | 0.5 | false | 0.1, 0.8, 0.1 |
| `puzzle-4x4-play` | 10 | 0.01 | 4 (task 2, 5); 16 (others) | 0.995 | 0.5 | false | 0.1, 0.8, 0.1 |
| `antmaze-large-navigate` | 50 | 0.05 | 4 | 0.995 | 0.5 | false | 0, 1, 0 |
| `antmaze-giant-navigate` | 50 | 0.05 | 4 | 0.995 | 0.5 | true | 0, 1, 0 |
| `cube-triple-play` | 25 | 0.001 | 4 | 0.999 | 0.5 | false | 0.1, 0.8, 0.1 |
| `cube-quadruple-play` | 10 | 0.001 | 16 | 0.999 | 0.1 | false | 0.1, 0.8, 0.1 |
| `puzzle-4x5-play` | 10 | 0.005 | 32 | 0.995 | 0.5 | false | 0.1, 0.8, 0.1 |
| `puzzle-4x6-play` | 10 | 0.005 | 32 | 0.995 | 0.5 | false | 0.1, 0.8, 0.1 |

</details>

## BibTeX

```bibtex
@inproceedings{zheng2026vast,
  title     = {Horizon Adaptive Offline Policy Learning via Value Stitching},
  author    = {Kexin Zheng and Xianyuan Zhan and Xintao Yan},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2026}
}
```

## Acknowledgments
This codebase is built on top of [SHARSA](https://github.com/seohongpark/horizon-reduction). We thank the research community for all contributions from prior studies.

## License
This project is licensed under the MIT License.
