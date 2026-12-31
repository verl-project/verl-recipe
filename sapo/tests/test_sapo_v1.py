"""CPU tests against the pinned V1 interfaces. No Ray cluster or inference server is started."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import hydra
import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from tensordict import TensorDict

from sapo.core import Predictions, SAPOConfig, build_sapo_targets, compute_sapo_loss
from sapo.engine import SAPOEngine, packed_predictions, sapo_actor_loss
from sapo.main_sapo import validate_sapo_config
from sapo.trainer import SAPOClient, SAPOTrainer
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.v1 import PPOTrainerSync
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.workers.config import HFModelConfig
from verl.workers.engine import EngineRegistry
from verl.workers.rollout.llm_server import LLMServerClient


@pytest.fixture
def cfg():
    with hydra.initialize_config_dir(version_base=None, config_dir=str(Path(__file__).parents[1] / "config")):
        return hydra.compose(config_name="sapo_trainer", overrides=["sapo.value_token_ids=[8,9]"])


def test_v1_config_and_engine_dispatch(cfg, tmp_path, monkeypatch):
    validate_sapo_config(cfg)
    validate_config(cfg, use_critic=False, use_reference_policy=False)
    trainer = SAPOTrainer(cfg)
    assert isinstance(trainer, PPOTrainerSync) and not trainer.use_critic and not trainer.use_reference_policy
    # Only load local model metadata. Verify the actual Hydra target used by TrainingWorker.
    (tmp_path / "config.json").write_text('{"model_type":"qwen2","architectures":["Qwen2ForCausalLM"],"vocab_size":10}')
    cfg.actor_rollout_ref.model.path = str(tmp_path)
    model = hydra.utils.instantiate(cfg.actor_rollout_ref.model, load_tokenizer=False, _convert_="partial")
    # The vLLM server converts the same config against the strict upstream dataclass schema.
    rollout_config = OmegaConf.create(OmegaConf.to_container(cfg.actor_rollout_ref.model, resolve=True))
    rollout_config.load_tokenizer = False
    rollout_model = omega_conf_to_dataclass(rollout_config, dataclass_type=HFModelConfig)
    assert model.model_type == rollout_model.model_type == "sapo_lm"
    # Select the registered class without constructing a device mesh or opening any devices.
    monkeypatch.setenv("VERL_ENGINE_DEVICE", "cuda")
    assert EngineRegistry.get_engine_cls(model.model_type, cfg.actor_rollout_ref.actor.strategy) is SAPOEngine
    cfg.actor_rollout_ref.rollout.n = 2
    with pytest.raises(ValueError, match="one on-policy"):
        validate_sapo_config(cfg)


def test_rollout_excludes_both_readouts_without_mutating_request(cfg, monkeypatch):
    generate = AsyncMock()
    monkeypatch.setattr(LLMServerClient, "generate", generate)
    params = {"temperature": 1.0, "logit_bias": {3: 0.5}}
    asyncio.run(SAPOClient(cfg).generate("agent", prompt_ids=[0], sampling_params=params))
    assert generate.await_args.kwargs["sampling_params"]["logit_bias"] == {3: 0.5, 8: -torch.inf, 9: -torch.inf}
    assert params["logit_bias"] == {3: 0.5}


@pytest.mark.parametrize("lengths", [(1, 1, 1, 1), (3, 1, 2, 2)])
def test_single_turn_matches_verl_gae_policy_and_value_gradients(cfg, lengths):
    config = SAPOConfig((8, 9), sarsa_coef=0)
    mask = torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
    rewards = torch.tensor([[0.5], [-0.5], [1.0], [-1.0]])
    scores = torch.zeros_like(mask, dtype=torch.float32).scatter_(1, torch.tensor(lengths)[:, None] - 1, rewards)
    old = Predictions(torch.full_like(scores, -2), torch.full_like(scores, 0.25), torch.zeros_like(scores))
    current = Predictions(
        (old.log_probs + torch.tensor([[1.3], [0.7], [1.1], [0.9]]).log()).requires_grad_(),
        torch.tensor([[0.7], [-0.2], [0.3], [0.1]]).expand_as(scores).clone().requires_grad_(),
        torch.ones_like(scores, requires_grad=True),
    )
    # Standard PPO on one decision per trajectory. Only the policy surrogate is token weighted.
    turns = torch.ones_like(rewards)
    advantages, returns = core_algos.compute_gae_advantage_return(
        rewards, old.v[:, :1], turns, config.gamma, config.lam
    )
    pg, _ = core_algos.compute_policy_loss_vanilla(
        old.log_probs,
        current.log_probs,
        advantages.expand_as(scores),
        mask,
        config=omega_conf_to_dataclass(cfg.actor_rollout_ref.actor),
    )
    vf, _ = core_algos.compute_value_loss(current.v[:, :1], returns, old.v[:, :1], turns, config.value_clip)
    baseline = pg + config.value_coef * vf
    targets = build_sapo_targets(mask, scores, old, config)
    loss, _ = compute_sapo_loss(current, old, targets, mask, config)
    torch.testing.assert_close(targets.advantages, advantages * mask, rtol=0, atol=0)
    torch.testing.assert_close(targets.returns, returns * mask, rtol=0, atol=0)
    torch.testing.assert_close(loss, baseline, rtol=0, atol=0)
    gradients = torch.autograd.grad(loss, current)
    torch.testing.assert_close(gradients[:2], torch.autograd.grad(baseline, current[:2]))
    assert gradients[2].count_nonzero() == 0
    print(f"lengths={lengths}, verl PPO={baseline.item():.9f}, SAPO without SARSA={loss.item():.9f}")


def test_packed_actor_queue_targets_and_backward(cfg, monkeypatch):
    torch.manual_seed(1)
    config = SAPOConfig(**cfg.sapo)
    # V1 stores complete trajectories, including observations, as jagged response tensors.
    data = tu.list_of_dict_to_tensordict(
        [
            dict(
                input_ids=torch.tensor(seq),
                responses=torch.tensor(seq[-len(mask) :]),
                response_mask=torch.tensor(mask),
                rm_scores=torch.tensor(rewards),
            )
            for seq, mask, rewards in [
                ([0, 1, 2, 3, 4, 5], [1, 1, 0, 1], [0.0, 0, 0, 1]),
                ([6, 7, 1], [1], [-0.5]),
                ([0, 0], [0], [0.0]),
            ]
        ]
    )
    tu.assign_non_tensor(data, temperature=1.0)
    logits = torch.randn(11, 10, requires_grad=True)
    data.update(packed_predictions(logits.detach(), data, config))
    meta = tq.KVBatchMeta(keys=["a_0_0", "b_0_0", "pad_0_0"], tags=[{}, {}, {"is_padding": True}], partition_id="train")

    def put(*, fields, keys, partition_id):
        assert isinstance(fields, TensorDict) and keys == meta.keys and partition_id == "train"
        data.update(fields)
        return meta

    monkeypatch.setattr(tq, "kv_batch_get", lambda *, select_fields, **kwargs: data.select(*select_fields))
    monkeypatch.setattr(tq, "kv_batch_put", put)
    trainer = SAPOTrainer(cfg)
    trainer.sapo = config
    metrics = {}
    trainer._compute_advantage(meta, metrics)
    assert metrics["sapo/turns"] == 3
    assert data["sapo_starts"].values().tolist() == [True, False, False, True, True, False]
    assert data["sapo_ends"].values().tolist() == [False, True, False, True, True, False]
    expected_q = logits.detach()[5, 8] - logits.detach()[5, 9]
    torch.testing.assert_close(data["sapo_q_targets"].values()[1], expected_q)
    torch.testing.assert_close(data["old_log_probs"].values()[4], logits.detach()[7, :8].log_softmax(-1)[1])
    tu.assign_non_tensor(data, batch_num_tokens=4, sapo_num_turns=3, dp_size=1)
    loss, metrics = sapo_actor_loss(packed_predictions(logits, data, config), data, dp_group=None, config=config)
    assert set(metrics) == {"policy_loss", "value_loss", "sarsa_loss"}
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[[0, 6, 9, 10]].count_nonzero() == 0
    assert logits.grad[8, 8:].count_nonzero() == 2
    assert logits.grad[8, :8].count_nonzero() == 0
