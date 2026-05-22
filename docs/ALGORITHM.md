# Bi-NAC algorithm: paper → code walkthrough

This doc is a short reader's guide for someone who has the [paper](../binac.pdf) open and wants to find the matching code. It is not a re-derivation; for the formal treatment see Sections 3 and Appendices A.2–A.4 of the paper.

## The three-turn rollout

For each training prompt $x$ Bi-NAC produces three pieces of text (paper §3, Figure 2):

1. **Initial attempt** $y_0 \sim \pi_\theta^L(\cdot \mid x)$ — actor.
2. **Critic feedback** $z \sim \pi_\phi^H(\cdot \mid x, y_0)$ — critic.
3. **Refined response** $y_1 \sim \pi_\theta^L(\cdot \mid x, y_0, z)$ — actor again, now conditioned on feedback.

Each step is a separate generation against the same actor or critic worker group; the prompt templates for math and code live in [`agent_system/multi_turn_rollout/binac_utils.py`](../agent_system/multi_turn_rollout/binac_utils.py) (`TURN1_TEMPLATE`, `TURN2_TEMPLATE`, `TURN3_TEMPLATE` for math, and the parallel `CODE_TURN*` for MBPP).

The orchestration is in [`agent_system/multi_turn_rollout/rollout_loop.py::TrajectoryCollector.binac_multi_turn_loop`](../agent_system/multi_turn_rollout/rollout_loop.py) (search for `def binac_multi_turn_loop`). At the end of the loop, each sample produces three rows in the training batch tagged with `turn ∈ {1, 2, 3}` — the trainer later uses this tag to route per-turn KL penalties (`_apply_score_objective`).

## The bilevel gradients (Eqs. 6–7)

Both gradients are derived from the Lagrangian
$$\mathcal{L}(\phi, \theta, \lambda) = U(\phi, \theta) + \lambda\bigl(L(\phi, \theta) - L(\phi, \theta^*(\phi))\bigr).$$

### Actor (lower level) — Eq. 7

$$\nabla_\theta \mathcal{L} = (1+\lambda)\,\mathbb{E}_{\tau}\bigl[(\nabla_\theta \log \pi_\theta^L(y_0\mid x) + \nabla_\theta \log \pi_\theta^L(y_1\mid x, y_0, z))\,R(x, y_1)\bigr]$$

This is a standard policy gradient summed over Turn 1 and Turn 3, scaled by $(1+\lambda)$. Autograd handles the gradient itself; the $(1+\lambda)$ scaling is folded into the per-turn reward via the SCoRe-style stage coefficients in [`verl/trainer/ppo/ray_trainer.py::RayPPOTrainer._apply_score_objective`](../verl/trainer/ppo/ray_trainer.py).

### Critic (upper level) — Eq. 6

$$\nabla_\phi \mathcal{L} = (1+\lambda)\,\mathbb{E}_{\tau \sim \pi_{\theta,\phi}}\!\bigl[\nabla_\phi \log \pi_\phi^H(z\mid x, y_0)\,R(x, y_1)\bigr] \; - \; \lambda\,\mathbb{E}_{\tau^* \sim \pi_{\theta^k,\phi}}\!\bigl[\nabla_\phi \log \pi_\phi^H(z\mid x, y_0)\,R(x, y_1)\bigr]$$

The two expectations differ only in which actor produces $y_0$ and $y_1$: the current actor $\theta$ for the first term, the reference snapshot $\theta^k$ for the second. After expanding through autograd, the formula reduces to a per-sample **contrastive reward** assigned to the Turn-2 critic step:

$$r_\phi(x) = (1+\lambda)\,R(x, y_1) \; - \; \lambda\,R(x, y_1^*)$$

That assignment happens inside `binac_multi_turn_loop`:

```python
if reg_ref_solver_wg is not None:
    reg_lambda = self.binac_cfg.get('reg_lambda', 1.0)
    contrastive_reward = (1.0 + reg_lambda) * llm_turn3_scores[i] - (reg_lambda * score_ref_rewards[i])
    t2_list[i]['score_turn_reward'] = float(contrastive_reward)
```

`llm_turn3_scores` is $R(x, y_1)$ from the current actor; `score_ref_rewards` is $R(x, y_1^*)$ from the reference rollout.

## The reference actor θ^k

Algorithm 1, line 24 says: *"Approximate $\theta^*$ via recent checkpoint k to get $\theta^k$."* In code this is two pieces:

1. **Snapshot cadence.** Every `binac_rl.reg_gap` training steps, [`ray_trainer.py`](../verl/trainer/ppo/ray_trainer.py) saves the current actor's FSDP checkpoint and reloads it into a dedicated `ref_policy_wg` worker group (search for `Syncing reference Solver`). This is the disk-based equivalent of `θ^k ← θ`.
2. **Reference rollout.** When the per-step training loop hands `reg_ref_solver_wg=self.ref_policy_wg` to `binac_multi_turn_loop`, the loop performs an extra Turn-3 generation pass through that frozen actor with the *current* critic feedback, producing $y_1^*$ and its reward `score_ref_rewards`. The reference actor never generates feedback itself — it only re-runs the refined-response step.

When `binac_rl.reg_enabled=False`, `reg_ref_solver_wg` is `None` and the contrastive term collapses to $R(x, y_1)$ alone (vanilla GRPO behaviour for the critic update).

## Stage scheduling

The paper trains in two stages (600 + 1000 iterations, see Appendix A.6). Stage transitions are configured via `binac_rl.stage_control.schedule` in [`configs/binac/HLT_LLT_RR_1_50_50_combined_lora.sh`](../configs/binac/HLT_LLT_RR_1_50_50_combined_lora.sh) — a list of `{step, stage_id, beta1, beta2, beta_L, beta_H, alpha}` entries that swap the per-turn KL penalties at fixed step counts. Stage logic is in `RayPPOTrainer._maybe_update_binac_stage` and the KL penalties are applied in `_apply_score_objective`.

## Per-turn LoRA / dual-actor mode

When `binac_rl.shared_actor=False` the critic ($\pi_\phi^H$) and actor ($\pi_\theta^L$) are held in separate worker groups: `high_actor_rollout_wg` and `actor_rollout_wg` respectively. The dispatch logic in `binac_multi_turn_loop` selects which worker generates each turn. LoRA adapters are stored under `high_actor/lora_adapter` and `low_actor/lora_adapter` inside each checkpoint; the load path in `_load_checkpoint` handles both subdirectories.

## Where to start reading

If you want to follow a single training step end-to-end:

1. [`verl/trainer/ppo/ray_trainer.py::RayPPOTrainer.fit`](../verl/trainer/ppo/ray_trainer.py) — outer training loop; calls `traj_collector.multi_turn_loop(...)` once per step.
2. [`agent_system/multi_turn_rollout/rollout_loop.py::TrajectoryCollector.multi_turn_loop`](../agent_system/multi_turn_rollout/rollout_loop.py) — dispatches to `binac_multi_turn_loop` when `binac_rl.enable=True`.
3. `binac_multi_turn_loop` — the 3-turn generation + contrastive-reward assembly.
4. Back in `fit`: advantage estimation, then `_train_single_actor` for each of `actor_rollout_wg` / `high_actor_rollout_wg`.

For the paper's algorithm reference, see Algorithm 1 in Appendix A.4 of [`binac.pdf`](../binac.pdf).
