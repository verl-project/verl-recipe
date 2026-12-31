# SAPO — Single-Rollout Autoregressive Policy Optimization

This recipe implements the shared actor–critic method in [Liang et al., arXiv:2608.19842v4](https://arxiv.org/html/2608.19842v4#S4).
One synchronous V1 rollout per prompt supplies the actions, state values and sampled-action values.
The actor optimizer updates one causal LM, including its original vocabulary projection. No critic worker or
extra model head is allocated. The recipe uses its own loss callback and leaves verl's built-in policy loss
named `sapo` (Soft Adaptive Policy Optimization) unchanged.

## Required `verl` version

See [`REQUIRED_VERL.txt`](REQUIRED_VERL.txt) for the pinned [verl v0.10.0](https://github.com/verl-project/verl/releases/tag/v0.10.0)
release and install command. Run from the root of this recipe repository, or from `recipe/` in a verl checkout.

```bash
./install_verl.sh --recipe sapo --show
./install_verl.sh --recipe sapo --yes
./sapo/run_sapo.sh --cfg job --resolve
```

For training, use a matching verl FSDP and vLLM environment with FlashAttention for packed sequences.
The launcher adds the repository root to `PYTHONPATH`. Make this checkout available at the same path on
each worker. The CPU tests below require no model download or running Ray cluster.

## Run a tool-using math agent

The example uses Qwen2.5-1.5B-Instruct and verl's `tool_agent` with a small [multiplication tool](tools.py).
Use verl-format Parquet data with chat messages in `prompt`, a `data_source` understood by the reward manager
and a `reward_model.ground_truth`. The example accepts the standard verl GSM8K train and test files.

```bash
./sapo/run_sapo.sh \
  data.train_files="$HOME/data/rlhf/gsm8k/train.parquet" \
  data.val_files="$HOME/data/rlhf/gsm8k/test.parquet" \
  trainer.n_gpus_per_node=1 \
  trainer.total_epochs=1
```

To use your own tools, set `actor_rollout_ref.rollout.multi_turn.function_tool_path` to an absolute Python file
with verl `@function_tool` functions. For a single-turn run, set `actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent`,
`actor_rollout_ref.rollout.multi_turn.enable=false` and `actor_rollout_ref.rollout.multi_turn.function_tool_path=null`.

**When changing models**, choose two unused vocabulary entries with `'sapo.value_token_ids=[positive_id,negative_id]'`.
The defaults are the [Qwen2.5 object-reference delimiters](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/tokenizer_config.json)
151646 and 151647, reserved here for text-only tasks. Never reserve padding, EOS, tool delimiters or tokens needed
in your task. `SAPOClient` suppresses both IDs on every vLLM request. The actor removes them from its softmax
and rejects sampled actions containing either ID.

## How a turn is trained

Each agent returns **one concatenated `AgentLoopOutput`** with a nonempty prompt. A contiguous run of ones in
`response_mask` is an action. Zeros separate actions with environment observations. A trailing observation may
hold the final reward. For example, with a two-token prompt the following indices are zero based.

| Input position | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Input | prompt | prompt | action | action | tool | tool | action |
| Response mask | — | — | 1 | 1 | 0 | 0 | 1 |
| Policy label predicted here | — | 2 | 3 | — | — | 6 | — |
| Value readout | — | V₁ | — | Q₁ | — | V₂ | Q₂ |

The last context logit predicts the first action token and supplies V on **disjoint vocabulary coordinates**.
Q uses the logit after the last action token, before seeing the next observation. The two readouts use
`(z_positive - z_negative) / value_temperature`. They never add tokens to the trajectory.

1. The [FSDP engine](engine.py) maps packed input positions to response slots. One frozen forward per micro-batch
   produces action log probabilities and both readouts. The [V1 trainer](trainer.py) stores them in TransferQueue.
2. The controller sums `rm_scores` from each action through the following observation. The final turn is terminal.
   The [core](core.py) computes GAE using frozen V, the state target `V + A`, and the SARSA target
   `reward + gamma * Q_next` using the next action in that same trajectory. Both bootstraps stop at termination.
3. Advantages are whitened over valid turns before broadcasting to action tokens. Singleton batches keep their raw
   advantage. The actor recomputes policy, V and Q together and backpropagates the joint loss once per micro-batch.
   PPO averages over generated tokens. Clipped V and Q regressions each average over turns in the optimizer
   mini-batch, including across data-parallel ranks.

## Configuration and scope

[The Hydra configuration](config/sapo_trainer.yaml) inherits `ppo_trainer`. The example uses unit-scale rewards.

| Override | Effect |
| --- | --- |
| `algorithm.gamma`, `algorithm.lam` | Turn discount and GAE trace decay |
| `sapo.normalize_advantages` | Whiten across valid turns using verl's sample-variance convention |
| `actor_rollout_ref.actor.clip_ratio` | Symmetric token-level PPO clip |
| `sapo.value_temperature`, `sapo.return_scale` | Scale the logit difference and convert readouts to reward units for TD targets |
| `sapo.value_clip`, `sapo.q_clip` | Independent clip widths in normalized readout units |
| `sapo.value_coef`, `sapo.sarsa_coef` | Weights of the state and sampled-action regressions |

Set `sapo.sarsa_coef=0` to retain clipped PPO with its V baseline. The supplied implementation targets synchronous
packed FSDP/FSDP2, sequence parallel size one, unfused LM logits and full-support vLLM sampling on the action
vocabulary. It uses zero KL and entropy coefficients. It does not implement asynchronous replay, split trajectories,
or the paper's environment-specific invalid-action penalty. The example is a training recipe, with no claims about
benchmark success rate, runtime or memory savings.

## CPU tests

```bash
# Only PyTorch and pytest
python -m pytest -q sapo/tests/test_sapo_core.py

# Also requires the pinned verl core, TransferQueue and its Python dependencies
python -m pytest -q sapo/tests
```

The tests compare single-turn losses and gradients with verl PPO, check V/Q causality and disjoint label support,
and run deterministic shared-backbone updates. The V1 tests use real jagged TensorDict batches and replace
the queue transport and generation RPC with in-memory test doubles.
