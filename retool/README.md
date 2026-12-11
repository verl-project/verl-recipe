# Retool

## Required `verl` version

See [`REQUIRED_VERL.txt`](REQUIRED_VERL.txt) for the upstream repository, install mode (rolling `main`, pinned release tag, or pinned git commit), and copy-pastable `pip` / `git` instructions where they exist.

[ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536)

## Overview
- Models:
  - GPU: [Qwen/Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct)
  - TPU (`torch_tpu` + `torchtitan`): [Qwen/Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B)
- SFT dataset: [JoeYing/ReTool-SFT](https://huggingface.co/datasets/JoeYing/ReTool-SFT)
- RL dataset: [BytedTsinghua-SIA/DAPO-Math-17k](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k)
- Val datasets: [Maxwell-Jia/AIME_2024](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024), [yentinglin/aime_2025](https://huggingface.co/datasets/yentinglin/aime_2025)

## How it works

 Retool's workflow is divided into two key phases:

1.  Cold Start and Supervised Fine Tuning (SFT)
    
     The data generation pipeline builds a high-quality dataset containing code-enhanced inference trajectories, and supervised fine-tuning enables the model to master basic Tool call (e.g., code execution) and analysis of the execution results.
    
2.  Dynamic Interaction and Policy Optimization (RL).
    
     With the verl Reinforcement Learning framework, the model dynamically inserts code blocks during inference and interacts with the tool environment in real-time, generating a hybrid trajectory of natural language thinking and code snippets, executing Python code when tool call markers are detected, and feeding execution results (success outputs/errors) back to the model for guiding the subsequent inference. This "think-execute-feedback" cycle, together with the design of rewards based on the accuracy of the final answer, enables the model to independently optimize the Tool call strategy, and improves the reasoning efficiency and computational accuracy.

## Installation

```bash
pip install verl==0.6.1
```

## SFT
1. Data preparation
```bash
python3 recipe/retool/retool_sft_preprocess.py
```

2. Training (GPU - Qwen2.5-32B)
```bash
bash recipe/retool/run_qwen2-32b_sft.sh
```

After 6 epoches, validation metrics:
- val-core/aime_2025/acc/mean@30: 0.24
- val-aux/num_turns/mean: 7.2

3. Training (TPU - Qwen3-30B-A3B MoE)
```bash
bash recipe/retool/run_qwen3_30b_a3b_sft_tpu.sh
```

## RL

### GRPO / DAPO (GPU - Qwen2.5-32B)
```bash
bash recipe/retool/run_qwen2-32b_dapo.sh
```

After 150 steps, validation metrics:
- val-core/aime_2025/acc/mean@30: 0.6
- val-aux/num_turns/mean: 10

### GRPO / DAPO (TPU - Qwen3-30B-A3B MoE)
```bash
bash recipe/retool/run_qwen3_30b_a3b_dapo_tpu.sh
```

### PPO (GPU - Qwen2.5-32B)

```bash
bash recipe/retool/run_qwen2-32b_ppo.sh
```

After 250 steps, validation metrics:
- val-core/aime_2025/acc/mean@30: 0.55
- val-aux/num_turns/mean: 8.3

## Daytona code interpreter (optional)

The scripts above use Sandbox Fusion. To run code in Daytona instead, point
`actor_rollout_ref.rollout.multi_turn.tool_config_path` at one of:

- `recipe/retool/daytona_tool_config.yaml`: Daytona v0 (default). Install `daytona>=0.210,<1` or
  `daytona[v0-sdk]>=2,<3`. With SDK 0.x, `DAYTONA_API_URL` selects the endpoint.
- `recipe/retool/daytona_v2_tool_config.yaml`: Daytona v2 (`api_version: "v2"`). Install `daytona>=2.12,<3`
  and set `DAYTONA_V2_API_URL` and `DAYTONA_API_KEY`. Set `image` to an image name or `img_...` id that has
  Python unless your v2 deployment has a default image; without one, create fails with `BadRequestError`.
  v2 rejects `snapshot`, `api_url`, an empty `DAYTONA_V2_API_URL`, and `DAYTONA_API_URL` or
  `DAYTONA_SERVER_URL` without `DAYTONA_V2_API_URL`, rather than falling back to v0 or Daytona Cloud.

verl creates and deletes one sandbox per tool call, so peak sandbox count follows rollout concurrency;
`rate_limit` caps concurrent Daytona calls per worker. Keep it below your organization's sandbox limit.
