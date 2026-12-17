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

### Code execution with BlinkVM

The RL scripts run the model's code through the tool in `actor_rollout_ref.rollout.multi_turn.tool_config_path`. [`blinkvm_tool_config.yaml`](blinkvm_tool_config.yaml) runs it in hosted [BlinkVM](https://blinkvm.dev) sandboxes, so there is no code execution service to deploy.

```bash
pip install blinkvm
export BLINK_SANDBOX_API_KEY="..."  # must also be set in the Ray workers' environment

bash recipe/retool/run_qwen2-32b_dapo.sh \
    actor_rollout_ref.rollout.multi_turn.tool_config_path=recipe/retool/blinkvm_tool_config.yaml
```

- Each tool call runs in a new `code-interpreter-v1` sandbox (Python with numpy, scipy, pandas) that is deleted after the call, so nothing carries over between calls. Internet access is off by default (`allow_internet_access`).
- The model gets stdout followed by stderr, then the traceback if the code raised. Code that runs longer than `default_timeout` seconds ends with `TimeoutError: Code execution timed out.`
- `rate_limit` caps the sandboxes each agent loop worker keeps open at once. When the team is at its sandbox limit, create backs off and retries up to `create_retries` times. A sandbox that is not deleted expires after `sandbox_timeout` seconds.

Its tests need no GPU or network. Run them from the verl root: `pytest recipe/retool/tests/test_blinkvm_sandbox_tool.py`.
