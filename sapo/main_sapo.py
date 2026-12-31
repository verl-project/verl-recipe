"""Hydra entry point for the SAPO V1 recipe."""

import hydra
from omegaconf import DictConfig

from .core import SAPOConfig


def validate_sapo_config(config: DictConfig) -> None:
    SAPOConfig(**config.sapo)
    ar = config.actor_rollout_ref
    rollout = ar.rollout
    if (
        config.trainer.v1.trainer_mode != "sync"
        or not config.transfer_queue.enable
        or config.critic.enable is not False
    ):
        raise ValueError("SAPO requires synchronous V1, TransferQueue and critic.enable=false")
    if (
        rollout.name != "vllm"
        or rollout.n != 1
        or rollout.temperature <= 0
        or rollout.top_p != 1
        or rollout.top_k != -1
    ):
        raise ValueError("Use one on-policy vLLM rollout with positive temperature, top_p=1 and top_k=-1")
    if ar.actor.strategy not in ("fsdp", "fsdp2") or ar.model.use_fused_kernels or not ar.model.use_remove_padding:
        raise ValueError("SAPO needs packed FSDP/FSDP2 with materialized logits")
    if (
        ar.actor.ulysses_sequence_parallel_size != 1
        or ar.actor.fsdp_config.ulysses_sequence_parallel_size != 1
        or ar.actor.fsdp_config.pad_to_length
    ):
        raise ValueError("The SAPO adapter requires unsharded packed sequences without static length padding")
    correction = config.algorithm.rollout_correction or {}
    if ar.actor.get("use_rollout_log_probs", False) or any(
        correction.get(key) for key in ("bypass_mode", "rollout_is", "rollout_rs", "score_centering")
    ):
        raise ValueError("SAPO recomputes a frozen actor anchor and requires on-policy sampling")
    if (
        ar.actor.use_kl_loss
        or config.algorithm.use_kl_in_reward
        or ar.actor.entropy_coeff
        or config.distillation.enabled
    ):
        raise ValueError("This recipe implements the PPO + V + SARSA objective without KL, entropy or distillation")


@hydra.main(config_path="config", config_name="sapo_trainer", version_base=None)
def main(config: DictConfig) -> None:
    import ray

    from verl.trainer.main_ppo import run_ppo
    from verl.utils.config import validate_config
    from verl.utils.device import auto_set_device

    from .trainer import SAPOTaskRunner

    auto_set_device(config)
    validate_sapo_config(config)
    validate_config(config, use_reference_policy=False, use_critic=False)
    run_ppo(config, task_runner_class=ray.remote(SAPOTaskRunner))


if __name__ == "__main__":
    main()
