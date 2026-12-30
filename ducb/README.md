# Dynamic Minimax Regret Optimization for Robust LLM Post-Training

**Accepted at ICLR 2027.**

Chengbo Zang<sup>1</sup>, Haoyu Dong<sup>1,2</sup>, Mehmet Kerem Turkcan<sup>3</sup>, Gil Zussman<sup>1</sup>, Zoran Kostic<sup>1</sup>, Javad Ghaderi<sup>1</sup>

> <sup>1</sup>Department of Electrical Engineering, Columbia University<br>
> <sup>2</sup>Department of Computer Science & Engineering, University of California, Santa Cruz<br>
> <sup>3</sup>Department of Civil Engineering, Columbia University

[![arXiv](https://img.shields.io/badge/arXiv-2610.06329-B31B1B.svg)](https://arxiv.org/abs/2610.06329) [![DUCB on TRL](https://img.shields.io/badge/TRL-DUCB-FFD21E.svg)](https://github.com/zk2172-columbia/ducb.git) [![license](https://img.shields.io/badge/License-Apache_2.0-15856B.svg)](../LICENSE)<br>
[![lab](https://img.shields.io/badge/lab-AIDL_Lab-1D4F91.svg)](https://www.aidl.ee.columbia.edu) [![lab](https://img.shields.io/badge/lab-NEAL-1D4F91.svg)](https://www.ee.columbia.edu/~jghaderi/) [![lab](https://img.shields.io/badge/lab-wim.net-1D4F91.svg)](https://wimnet.ee.columbia.edu)

## Overview

**DUCB-OGD** adapts the training data mixture during LLM post-training. DUCB uses discounted loss estimates and an exploration bonus to prioritize sources where the model performs poorly or has seen little recent data. Each update uses feedback from the sampled batch without re-evaluating earlier examples. In the paper, we establish a dynamic minimax regret bound of $\tilde{O}(K^{1/4}T^{3/4})$ and demonstrate improved worst-group performance across SFT, DPO, and GRPO with negligible computational overhead.

This recipe applies DUCB to **synchronous GRPO** in veRL. It compares uniform source sampling with DUCB on a collection of reasoning tasks (ARC, Countdown, and Zebra). The V1 trainer averages valid rollout rewards for each prompt and updates the sampler once per batch after the actor update, before checkpointing. The recipe requires no changes to VERL core or its metrics.

## Quick Start

### Installation

This recipe targets [veRL v0.10.0](https://github.com/verl-project/verl/tree/v0.10.0) and uses the FSDP and vLLM environment. See [REQUIRED_VERL.txt](REQUIRED_VERL.txt) for the exact version specification.

```bash
uv sync --extra fsdp --extra vllm
source .venv/bin/activate
```

### Prepare the data

Download and prepare the [combined data from SEC](https://github.com/ServiceNow/sec/tree/12729ee389cb96cecc05379c6befffe7b226b0d5/data/combined) from Chen et al., [*Self-Evolving Curriculum for LLM Reasoning*](https://arxiv.org/abs/2505.14970), Section 3.3.

```bash
python -m recipe.ducb.run_reasoning --mode prepare --data-dir data/reasoning_seed42
```

### Compare uniform sampling and DUCB

The [Reasoning recipe](config/experiment/reasoning.yaml) runs uniform sampling and DUCB sequentially. We used two A100 40 GB GPUs on one node. Each sampler has a budget of 10,000 prompts. Each prompt generates five rollouts.

```bash
python -m recipe.ducb.run_reasoning --mode train --data-dir data/reasoning_seed42 \
  --models Qwen/Qwen2.5-1.5B-Instruct --samplers uniform ducb \
  --nnodes 1 --ngpus 2 --tp-size 2 --seed 42
```

## Results

At the step-150 checkpoint, DUCB increased the minimum task reward by **2.70 pp** while reducing the average by 1.03 pp. Validation sampled one completion per prompt with temperature 0.7, top-p 0.8, and top-k 20. Mean rewards include 0.1 partial credit for formatting.

| Step | Sampler | ARC / Countdown / Zebra | *Minimum* | Average |
| --- | --- | ---: | ---: | ---: |
| 150 | Uniform | 22.83 / 17.54 / 42.29 | 17.54 | 27.55 |
| 150 | DUCB | 23.28 / 20.24 / 36.05 | **20.24** | 26.52 |

![train-reward](assets/figure-1.png)
*Fig. GRPO train rewards and sampling weights.*

## Limitations

- **Synchronous training.** DUCB updates sampling probabilities once per GRPO training step. Asynchronous training and data-loader prefetching are currently untested.
- **Source-level sampling.** DUCB adapts sampling probabilities across predefined data sources. It does not perform example-level selection within each source.

## Acknowledgments

This work was supported in part by NSF grant CNS-2450567 and EEC-2133516, NSF grant CNS-2038984 and corresponding support from the Federal Highway Administration, MediaTek Inc USA, NSF grant CNS-2148128 and by funds from federal agency and industry partners as specified in the Resilient \& Intelligent NextG Systems (RINGS) program, and ARO grant W911NF2210031. We gratefully acknowledge use of the research computing resources of the Empire AI Consortium, Inc, with support from Empire State Development of the State of New York, the Simons Foundation, and the Secunda Family Foundation. We would also like to thank the anonymous reviewers for their suggestions and insights that improved this work.

## Citation

C. Zang, H. Dong, M. K. Turkcan, G. Zussman, Z. Kostic, and J. Ghaderi, “Dynamic minimax regret optimization for robust LLM post-training,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2027. [Online]. Available: https://arxiv.org/abs/2610.06329
