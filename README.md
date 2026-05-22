# Bi-NAC: Bilevel Natural Language Actor-Critic

This is the official implementation of **"RL with Learnable Textual Feedback: A Bilevel Approach"** (Singh\*, Sredharan\*, Chakraborty, Bedi — ICML 2026).

[![Paper](https://img.shields.io/badge/arXiv-TBD-b31b1b.svg)](https://arxiv.org/abs/TBD)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

Bi-NAC jointly trains a **critic LLM** that produces textual feedback and an **actor LLM** that uses that feedback to refine its responses, via a Stackelberg bilevel objective. Unlike methods that treat critic feedback as a fixed external signal, Bi-NAC explicitly optimizes the critic for the actor's downstream reward after feedback-conditioned adaptation. Across MATH-500, MBPP, and GPQA the resulting actor reaches GRPO-level accuracy with roughly half the parameters.

## What the algorithm does

For each training prompt $`x`$:

1. **Initial attempt**: $`y_{0} \sim \pi_{\theta}^{L}(\cdot \mid x)`$ — actor produces a first response.
2. **Critic feedback**: $`z \sim \pi_{\phi}^{H}(\cdot \mid x, y_{0})`$ — critic generates textual feedback on the initial response.
3. **Refined response**: $`y_{1} \sim \pi_{\theta}^{L}(\cdot \mid x, y_{0}, z)`$ — actor produces a refined response conditioned on the feedback.

The actor is updated by standard policy gradient on $`R(x, y_{1})`$. The critic is updated by a Stackelberg-bilevel gradient (Eq. 6 in the paper) that compares the reward obtained under the current actor against the reward obtained under a periodically-refreshed snapshot $`\theta^{k}`$ of the actor:

```math
\nabla_{\phi}\,\mathcal{L} \;=\; (1+\lambda)\;\mathbb{E}_{\tau \sim \pi_{\theta,\phi}}\!\bigl[\nabla_{\phi} \log \pi_{\phi}^{H}(z \mid x, y_{0})\, R(x, y_{1})\bigr] \;-\; \lambda\;\mathbb{E}_{\tau^{*} \sim \pi_{\theta^{k},\phi}}\!\bigl[\nabla_{\phi} \log \pi_{\phi}^{H}(z \mid x, y_{0})\, R(x, y_{1})\bigr]
```

This contrastive reward is implemented at [`agent_system/multi_turn_rollout/rollout_loop.py`](agent_system/multi_turn_rollout/rollout_loop.py); the reference actor $`\theta^{k}`$ is snapshotted every `binac_rl.reg_gap` training steps in [`verl/trainer/ppo/ray_trainer.py`](verl/trainer/ppo/ray_trainer.py).

## Installation

```bash
git clone <repo-url>
cd Bi-Natural-Language-Actor-Critic
./install.sh
```

This installs both the vendored `verl` framework and the `agent_system` package in editable mode (`pip install -e .`).

## Data preparation

We use **DAPO-Math-17k** for training and **MATH-500** for evaluation. Each preprocessing script writes a parquet file with the canonical schema `{data_source, prompt: [{role, content}], ability, reward_model: {style, ground_truth}, extra_info}`.

```bash
python examples/binac_data_preprocess/dapo.py     --local_dir data/math/dapo
python examples/binac_data_preprocess/math_500.py --local_dir data/math/math500
```

For MBPP, GPQA, and AIME variants used in the paper's other tables, follow the same template — one file per dataset, emitting the same schema.

## Training

| Method | Launcher | What it runs |
| :--- | :--- | :--- |
| **Bi-NAC (main)** | `bash scripts/train/run_binac_bi.sh` | Full bilevel: stage 1 → stage 2, $\lambda=1$, `reg_gap=50` |
| **Bi-NAC (ablation)** | `bash scripts/train/run_binac_alt.sh` | Combined-LoRA variant without `reg_gap=50` |
| **SCoRe** | `bash scripts/train/run_score.sh` | SCoRe baseline (fixed task-agnostic feedback) |
| **GRPO** | `bash scripts/train/run_grpo.sh` | Vanilla GRPO baseline |

Each launcher takes an optional model path and save directory as positional arguments. For multi-node SLURM clusters, see the sbatch templates under [`configs/slurm/`](configs/slurm/).

## Repository layout

- [`agent_system/`](agent_system/) — Bi-NAC environments (`binac_math.py`, `binac_code.py`, `binac_physics.py`), the three-turn rollout loop, critique/reward-shaping helpers
- [`verl/`](verl/) — vendored verl framework with the Bi-NAC trainer integration in [`verl/trainer/ppo/ray_trainer.py`](verl/trainer/ppo/ray_trainer.py)
- [`configs/binac/`](configs/binac/) — Hydra-override shell configs for the three in-use methods
- [`configs/slurm/`](configs/slurm/) — sbatch templates for multi-node training
- [`examples/binac_data_preprocess/`](examples/binac_data_preprocess/) — per-dataset parquet generators
- [`scripts/train/`](scripts/train/) — entry-point launchers
- [`utils/`](utils/) — evaluation, inference, and checkpoint utilities

## Paper-to-code mapping

| Paper term | Code identifier | Where |
| :--- | :--- | :--- |
| Higher-level critic $`\pi_{\phi}^{H}`$ | `high_actor_rollout_wg` | `ray_trainer.py` |
| Lower-level actor $`\pi_{\theta}^{L}`$ | `actor_rollout_wg` | `ray_trainer.py` |
| Reference actor $`\theta^{k}`$ | `ref_policy_wg` | `ray_trainer.py` |
| Initial attempt $`y_{0}`$ | `z_responses` | `rollout_loop.py` |
| Critic feedback $`z`$ | `g_feedbacks` | `rollout_loop.py` |
| Refined response $`y_{1}`$ | `y_hat_responses` | `rollout_loop.py` |
| Lagrange multiplier $`\lambda`$ | `binac_rl.reg_lambda` | `ppo_trainer.yaml` |
| Snapshot cadence (steps) | `binac_rl.reg_gap` | `ppo_trainer.yaml` |
| Contrastive reward (Eq. 6) | `contrastive_reward` | `rollout_loop.py:~1738` |

## Citation

```bibtex
@inproceedings{singh2026rl,
  title     = {RL with Learnable Textual Feedback: A Bilevel Approach},
  author    = {Singh, Utsav and Sredharan, Sidhaarth and Chakraborty, Souradip and Bedi, Amrit Singh},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {PMLR},
  volume    = {306},
  year      = {2026},
}
```

## License

Apache 2.0 — see [`LICENSE`](LICENSE). Portions of `verl/` are derived from [verl](https://github.com/volcengine/verl); `agent_system/environments/` retains attributions to the verl-agent (GiGPO) team.
