# SPDX-License-Identifier: Apache-2.0
"""CPU coverage of SCOUT with V1's real scheduler, jagged tensors and loss functions."""

import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import transfer_queue as tq
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from scout import scout_trainer
from scout.objectives import group_advantages, opd_advantages
from scout.off_policy_buffer import OffPolicyReplayBuffer, Trajectory
from scout.scout_trainer import ScoutTrainer, validate_scout
from scout.teacher import TeacherWorker, response_log_probs
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.trainer.utils.config import validate_config
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict


@pytest.fixture
def config():
    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "config")):
        cfg = compose(config_name="scout_trainer", overrides=["trainer.device=cpu"])
    OmegaConf.resolve(cfg)
    return cfg


def trajectory(index, reward=1.0):
    return Trajectory((1, 2), (3, 4, index, 9), reward, "openai/gsm8k", "6")


def test_priority_eviction_and_threshold():
    buffer = OffPolicyReplayBuffer(2, min_reward=0.5, seed=4)
    assert buffer.sample(4) == []
    for score in (0.49, -1, math.nan, math.inf):
        buffer.add(trajectory(0, score))
    buffer.add(Trajectory((1,), (9,), 1.0, "openai/gsm8k", "6"))
    assert len(buffer) == 0
    buffer.add(trajectory(1, 0.5))
    assert buffer.sample(9) == [trajectory(1, 0.5)]
    for i, score in enumerate((1.0, 0.9, 0.8, 0.9), 2):
        buffer.add(trajectory(i, score))
    assert set(buffer.sample(9)) == {trajectory(2), trajectory(5, 0.9)}
    assert len(buffer) == 2
    with pytest.raises(ValueError):
        OffPolicyReplayBuffer(0, 0.5, 4)


def test_seeded_replay_without_replacement():
    buffers = [OffPolicyReplayBuffer(8, min_reward=1, seed=42) for _ in range(2)]
    for buffer in buffers:
        for i in range(12):
            buffer.add(trajectory(i))
    for _ in range(3):
        sample = buffers[0].sample(5)
        assert sample == buffers[1].sample(5)
        assert len(set(sample)) == 5
        assert all(row.response[2] >= 4 for row in sample)


def test_grpo_interleaved_groups_mask_and_clipping():
    rewards = torch.tensor([1.0, 2.0, 3.0, 2.0])
    mask = torch.tensor([[1, 1], [1, 0], [1, 0], [1, 1]])
    groups = ["a", "b", "a", "b"]
    scale = 1 / (math.sqrt(2) + 1e-6)
    expected = torch.tensor([[-scale, -scale], [0.0, 0.0], [scale, 0.0], [0.0, 0.0]])
    torch.testing.assert_close(group_advantages(rewards, groups, mask, 5), expected)
    torch.testing.assert_close(group_advantages(rewards, groups, mask, 0.25), expected.clamp(-0.25, 0.25))
    with pytest.raises(ValueError, match="at least two"):
        group_advantages(rewards[:1], ["a"], mask[:1], 5)


def test_sampled_reverse_kl_and_clipped_actor_loss(config):
    old = torch.tensor([[-2.0, -1.0], [-3.0, -2.0]], requires_grad=True)
    teacher = torch.tensor([[-1.0, -2.0], [-2.5, math.nan]], requires_grad=True)
    mask = torch.tensor([[1, 1], [1, 0]])
    rewards = torch.tensor([0.0, 1.0])
    config.scout.opd_kl_coef = 0.5
    adv = opd_advantages(old, teacher, mask, rewards, ["a", "a"], config.scout)
    assert not adv.requires_grad
    torch.testing.assert_close(adv, torch.tensor([[0.5, -0.5], [0.25, 0.0]]))
    current = (old.detach() + torch.tensor([[1.5, 0.5], [1.1, 1.0]]).log()).requires_grad_()
    loss, _ = compute_policy_loss_vanilla(
        old.detach(), current, adv, mask, config=omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    )
    assert loss.item() == pytest.approx(-(1.2 * 0.5 - 0.8 * 0.5 + 1.1 * 0.25) / 3)
    loss.backward()
    torch.testing.assert_close(current.grad, torch.tensor([[0.0, 0.0], [-1.1 * 0.25 / 3, 0.0]]))
    assert teacher.grad is None and old.grad is None

    config.scout.opd_loss_mode = "mixed"
    scale = 0.5 / (math.sqrt(0.5) + 1e-6)
    mixed = opd_advantages(old, teacher, mask, rewards, ["a", "a"], config.scout)
    torch.testing.assert_close(mixed, adv + torch.tensor([[-scale, -scale], [scale, 0.0]]))
    config.scout.advantage_clip = 0.1
    assert opd_advantages(old, teacher, mask, rewards, ["a", "a"], config.scout).abs().max() <= 0.1
    with pytest.raises(ValueError, match="align"):
        opd_advantages(old, teacher[:, :1], mask, rewards, ["a", "a"], config.scout)


def test_v1_hydra_config(config):
    validate_scout(config)
    validate_config(config, use_reference_policy=False, use_critic=False)
    assert config.trainer.use_v1 and config.trainer.v1.trainer_mode == "sync"
    assert config.transfer_queue.enable
    assert config.actor_rollout_ref.rollout.response_length == config.data.max_response_length


@pytest.mark.parametrize(
    "key,value",
    [
        ("scout.teacher_refresh_interval", 0),
        ("scout.grpo_group_size", 1),
        ("scout.off_policy_buffer_size", -1),
        ("scout.advantage_clip", math.nan),
        ("scout.opd_loss_mode", "typo"),
        ("trainer.v1.trainer_mode", "separate_async"),
        ("distillation.enabled", True),
        ("trainer.resume_mode", "auto"),
    ],
)
def test_invalid_config(config, key, value):
    OmegaConf.update(config, key, value)
    with pytest.raises(ValueError):
        validate_scout(config)


def mock_v1(monkeypatch, config, reward=1.0):
    """Mock only storage and worker RPCs. PPOTrainerSync.step and _step_once run unchanged."""
    teacher = Mock()
    trainer = ScoutTrainer(config, teacher)
    trainer.total_training_steps = 5
    trainer.curr_step_profile = False
    trainer.checkpoint_manager = Mock()
    trainer.reward_loop_manager = Mock()
    batch = tq.KVBatchMeta(keys=["u_0_0", "u_1_0"], tags=[{}, {}], partition_id="train")
    data = list_of_dict_to_tensordict(
        [
            dict(
                uid="u",
                prompts=torch.tensor([1, 2]),
                responses=torch.arange(length) + 3,
                response_mask=torch.ones(length, dtype=torch.long),
                old_log_probs=torch.full((length,), -2.0),
                rm_scores=torch.tensor([0.0] * (length - 1) + [score]),
                reward_model={"ground_truth": "6"},
                data_source="openai/gsm8k",
            )
            for length, score in [(3, reward), (2, 0.0)]
        ]
    )
    trace = []
    version = 0

    def score(rows):
        trace.append(("score", trainer.global_steps, version))
        return version, [torch.full((len(row.response),), -1.5 + version * 0.25) for row in rows]

    def refresh(rows, ratio):
        assert all(row.reward == 1.0 and len(row.response) == 3 for row in rows)
        assert 0 < ratio < 1
        trace.append(("refresh", trainer.global_steps))
        return {"scout/active_groups": 1}

    def sync():
        nonlocal version
        version += 1
        trace.append(("sync", trainer.global_steps, version))
        return version

    def write(*, keys, partition_id, fields):
        assert keys == batch.keys and partition_id == "train"
        data.update(fields)
        return batch

    def update(batch, metrics):
        first, second = data["advantages"].unbind()
        assert (len(first), len(second)) == (3, 2)
        trace.append(("student", trainer.global_steps, first[0].item()))
        return batch

    teacher.score.remote.side_effect = score
    teacher.refresh.remote.side_effect = refresh
    teacher.sync_weights.remote.side_effect = sync
    monkeypatch.setattr(scout_trainer.ray, "get", lambda result: result)
    monkeypatch.setattr(tq, "kv_batch_get", lambda **kwargs: data.select(*kwargs["select_fields"]))
    monkeypatch.setattr(tq, "kv_batch_put", write)
    trainer._sample_replay = Mock(return_value=(batch, {}, None))
    trainer._compute_old_log_prob = Mock(return_value=batch)
    trainer._update_actor = update
    return trainer, trace


def test_v1_refresh_schedule_and_next_step_scores(monkeypatch, config):
    trainer, trace = mock_v1(monkeypatch, config)
    for step in range(1, 6):
        trainer.global_steps = step
        metrics = {}
        trainer.step(metrics, {})
        assert metrics["scout/teacher_version"] == step // 2
        assert metrics["scout/scoring_version"] == (step - 1) // 2
    assert trace == [
        ("score", 1, 0),
        ("student", 1, 0.5),
        ("score", 2, 0),
        ("student", 2, 0.5),
        ("refresh", 2),
        ("sync", 2, 1),
        ("score", 3, 1),
        ("student", 3, 0.75),
        ("score", 4, 1),
        ("student", 4, 0.75),
        ("refresh", 4),
        ("sync", 4, 2),
        ("score", 5, 2),
        ("student", 5, 1.0),
    ]


def test_empty_replay_and_stale_scorer(monkeypatch, config):
    trainer, _ = mock_v1(monkeypatch, config, reward=0.0)
    trainer.global_steps = 2
    trainer.step({}, {})
    trainer.teacher.refresh.remote.assert_not_called()
    assert trainer.teacher_version == 0
    trainer.teacher_version = 1
    with pytest.raises(RuntimeError, match="Expected teacher version"):
        trainer.step({}, {})


class TinyPolicy(torch.nn.Module):
    """A bigram LM makes gradients on each prefix and suffix position directly observable."""

    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.zeros(10, 10))
        self.generation_config = SimpleNamespace(eos_token_id=9)

    @property
    def device(self):
        return self.table.device

    def forward(self, input_ids, use_cache):
        return SimpleNamespace(logits=self.table[input_ids])

    def generate(self, input_ids, attention_mask, generation_config):
        assert input_ids.tolist() == [[1, 2, 3, 4]]
        assert generation_config.num_return_sequences == 2
        assert generation_config.max_new_tokens == 6
        return torch.tensor([[1, 2, 3, 4, 6, 9, 0], [1, 2, 3, 4, 7, 8, 9]])


def test_teacher_gradient_and_snapshot_publication(monkeypatch, config):
    from scout import teacher

    config.scout.grpo_group_size = 2
    config.scout.teacher_lr = 0.01
    config.data.max_response_length = 8
    tokenizer = Mock(eos_token_id=9, pad_token_id=0)
    tokenizer.decode.side_effect = lambda ids, **kwargs: f"#### {ids[2]}"
    monkeypatch.setattr(teacher.AutoTokenizer, "from_pretrained", lambda *args: tokenizer)
    monkeypatch.setattr(teacher.AutoModelForCausalLM, "from_pretrained", lambda *args, **kwargs: TinyPolicy())
    worker = TeacherWorker(config)
    row = trajectory(6)
    before_version, before = worker.score([row])
    assert before_version == 0
    torch.testing.assert_close(before[0], torch.full((4,), -math.log(10)))
    stats = worker.refresh([row], 0.5)
    assert stats["scout/active_groups"] == 1 and stats["scout/teacher_reward"] == 0.5
    assert [call.args[0] for call in tokenizer.decode.call_args_list] == [(3, 4, 6, 9), (3, 4, 7, 8, 9)]
    assert not worker.policy.table[:4].any()  # No loss on the prompt or the two prefix tokens.
    assert worker.policy.table[4, 6] > 0 and worker.policy.table[4, 7] < 0
    assert not worker.policy.table[9].any()  # No target after EOS.
    torch.testing.assert_close(worker.score([row])[1][0], before[0])
    assert worker.sync_weights() == 1
    version, after = worker.score([row])
    assert version == 1 and after[0][2] > before[0][2]
    torch.testing.assert_close(after[0], response_log_probs(worker.policy, row.prompt, row.response))
    tokenizer.decode.side_effect = None
    tokenizer.decode.return_value = "#### 6"
    snapshot = worker.policy.table.detach().clone()
    assert worker.refresh([row], 0.5)["scout/active_groups"] == 0
    torch.testing.assert_close(worker.policy.table, snapshot)


def test_flat_groups_skip_sync_and_failed_publication_stops_training(monkeypatch, config):
    config.scout.teacher_refresh_interval = 3
    trainer, _ = mock_v1(monkeypatch, config)
    trainer.global_steps = 3
    trainer.teacher.refresh.remote.side_effect = lambda *_: {"scout/active_groups": 0}
    metrics = {}
    trainer.step(metrics, {})
    assert metrics["scout/refreshed"] == 0 and trainer.teacher_version == 0
    trainer.teacher.sync_weights.remote.assert_not_called()

    trainer.teacher.refresh.remote.side_effect = lambda *_: {"scout/active_groups": 1}
    trainer.teacher.sync_weights.remote.side_effect = lambda: 2
    trainer.global_steps = 6
    trainer.total_training_steps = 6
    with pytest.raises(RuntimeError, match="after sync"):
        trainer.step({}, {})
    assert trainer.teacher_version == 0


def test_failed_student_update_does_not_refresh(monkeypatch, config):
    trainer, _ = mock_v1(monkeypatch, config)
    trainer.global_steps = 2
    trainer._update_actor = Mock(side_effect=RuntimeError("student update failed"))
    with pytest.raises(RuntimeError, match="student update failed"):
        trainer.step({}, {})
    trainer.teacher.refresh.remote.assert_not_called()


def test_tiny_qwen_cpu_generation_and_update(config, tmp_path, monkeypatch):
    """Exercise real HF generation and checkpoint loading offline with controlled verifier outcomes."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import AutoTokenizer, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(123)
    vocab = {str(i): i for i in range(16)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab=vocab, unk_token="0")), eos_token="15", pad_token="0"
    )
    tokenizer.save_pretrained(tmp_path)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            eos_token_id=15,
            pad_token_id=0,
            bos_token_id=1,
            tie_word_embeddings=True,
        )
    )
    model.save_pretrained(tmp_path)
    config.scout.teacher_model = str(tmp_path)
    config.scout.teacher_lr = 0.001
    config.scout.grpo_group_size = 2
    config.data.max_response_length = 7
    worker = TeacherWorker(config)
    worker.check_tokenizer(AutoTokenizer.from_pretrained(tmp_path))
    verifier = Mock(side_effect=[1.0, 0.0])
    monkeypatch.setattr("scout.teacher.default_compute_score", verifier)
    row = trajectory(6)
    version, before = worker.score([row])
    assert version == 0
    assert worker.refresh([row], 0.5)["scout/active_groups"] == 1
    assert verifier.call_count == 2
    torch.testing.assert_close(before[0], worker.score([row])[1][0], rtol=0, atol=0)
    assert worker.sync_weights() == 1
    version, after = worker.score([row])
    assert version == 1 and not torch.equal(before[0], after[0])
