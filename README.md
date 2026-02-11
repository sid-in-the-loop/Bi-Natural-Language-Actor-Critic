# BiNAC: Bi-Level Optimization for Multi-Turn Agentic Reasoning 🚀

[![Paper](https://img.shields.io/badge/arXiv-2602.XXXXX-b31b1b.svg)](https://arxiv.org/abs/2602.XXXXX)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

**BiNAC** (Bi-Level Nash Actor-Critic) is a reinforcement learning framework designed to improve the reasoning capabilities of Large Language Models (LLMs) through hierarchical multi-turn optimization. It leverages a high-level model to provide guiding feedback and a low-level model to perform iterative refinement, optimized via a bi-level objective.

---

## 🌟 Overview

Reinforcement learning from human feedback (RLHF) and pure RL (like GRPO) have significantly improved LLM reasoning. However, complex multi-step problems often require iterative refinement. **BiNAC** introduces:

- **Hierarchical Multi-Turn Loop**: A structured three-turn process (Initial Solve $\rightarrow$ Feedback $\rightarrow$ Refinement).
- **Bi-Level Optimization**: Simultaneous optimization of the "High-Level Actor" (feedback generator) and "Low-Level Actor" (problem solver).
- **Hybrid Reward Signal**: Combines final correctness with intermediate verification quality.

BiNAC consistently outperforms standard RL baselines on challenging benchmarks like MATH and MBPP.

---

## ⚙️ Installation

Install the required dependencies and the BiNAC package:

```bash
# Clone the repository
git clone https://github.com/ssmurali/binac.git
cd binac

# Install dependencies
./install.sh
```

---

## 📊 Data Preparation

We use the DAPO dataset for training and MATH-500 for evaluation. Run the following script to download and align the datasets:

```bash
python scripts/prepare_data.py
```

Datasets are saved to `data/math/dapo/` and `data/math/math500/`.

---

## 🚀 Running the Code

### Training Benchmarks

We provide standalone scripts for various training configurations:

| Method | Script | Description |
| :--- | :--- | :--- |
| **BiNAC Bi-Level** | `bash scripts/train/run_binac_bi.sh` | Full hierarchical optimization (Stage 1 & 2) |
| **BiNAC Alt** | `bash scripts/train/run_binac_alt.sh` | Alternative combined LoRA configuration |
| **SCoRe** | `bash scripts/train/run_score.sh` | SCoRe baseline implementation |
| **GRPO** | `bash scripts/train/run_grpo.sh` | Pure GRPO baseline |

### SLURM Submission

For large-scale training on clusters, use the provided sbatch templates:

```bash
# Submit Bi-Level training
sbatch configs/slurm/submit_binac_bilevel_48h.sbatch configs/binac/HLT_LLT_RR_1_50_50_combined_lora.sh
```

---

## 📂 Repository Structure

- `agent_system/`: Core logic for BiNAC environments and rollout loops.
- `configs/`: Hydra configurations and SLURM sbatch templates.
- `scripts/`: Data preparation and training execution scripts.
- `utils/`: Evaluation and post-processing utilities.
- `verl/`: Underlying RL framework (based on VERL).

---

## 📝 Citation

If you use BiNAC in your research, please cite our arXiv paper:

```bibtex
@misc{murali2026binac,
  title={BiNAC: Bi-Level Optimization for Multi-Turn Agentic Reasoning},
  author={S. Murali and others},
  year={2026},
  eprint={2602.XXXXX},
  archivePrefix={arXiv},
  primaryClass={cs.LG}
}
```

---

## 📜 License

This project is licensed under the Apache 2.0 License.
