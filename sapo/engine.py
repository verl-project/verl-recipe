"""FSDP adapter for the V1 actor. The underlying Hugging Face model stays a causal LM."""

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_id
from verl.utils.metric import Metric
from verl.workers.engine import EngineRegistry, FSDPEngineWithLMHead

from .core import Predictions, SAPOConfig, Targets, compute_sapo_loss, extract_sapo_predictions


def packed_predictions(logits: torch.Tensor, data: TensorDict, config: SAPOConfig) -> dict[str, torch.Tensor]:
    """Map input offsets to response offsets without shifting across a packed sequence boundary."""
    inputs, responses = data["input_ids"], data["responses"]
    offsets = responses.offsets()
    lengths = offsets.diff()
    if (inputs.offsets().diff() <= lengths).any():
        raise ValueError("Each SAPO trajectory needs a nonempty prompt before its first action")
    labels = responses.values()
    # Each response is a suffix of its own sequence. Subtract the packed response end to
    # convert a flat response index to a flat index in the longer prompt + response stream.
    delta = torch.repeat_interleave(inputs.offsets()[1:] - offsets[1:], lengths, output_size=labels.numel())
    positions = torch.arange(labels.numel(), device=labels.device) + delta
    predictions = extract_sapo_predictions(
        logits, labels, positions, data["response_mask"].values(), config, temperature=data["temperature"]
    )
    return {
        key: torch.nested.nested_tensor_from_jagged(value, offsets)
        for key, value in zip(("log_probs", "sapo_v", "sapo_q"), predictions, strict=True)
    }


@EngineRegistry.register(model_type="sapo_lm", backend=["fsdp", "fsdp2"])
class SAPOEngine(FSDPEngineWithLMHead):
    def _build_module(self):
        # The registry key selects the adapter. Use the stock causal LM loader and checkpoint format.
        self.model_config.model_type = "language_model"
        return super()._build_module()

    def prepare_model_outputs(self, output, output_args, micro_batch, logits_processor_func):
        return packed_predictions(output.logits.squeeze(0), micro_batch, micro_batch["sapo_config"])

    def forward_backward_batch(self, data, loss_function, forward_only=False):
        if not forward_only:
            # FSDP already counts action tokens. Count turns separately before splitting micro-batches.
            turns = data["sapo_starts"].values().sum().to(get_device_id())
            torch.distributed.all_reduce(turns, group=self.get_data_parallel_group())
            tu.assign_non_tensor(data, sapo_num_turns=turns.item())
        return super().forward_backward_batch(data, loss_function, forward_only)


def sapo_actor_loss(model_output, data, dp_group, *, config: SAPOConfig):
    """V1 loss callback. FSDP averages ranks and sums accumulated micro-batch gradients."""
    current = Predictions(*(model_output[k].values() for k in ("log_probs", "sapo_v", "sapo_q")))
    old = Predictions(*(data[k].values() for k in ("old_log_probs", "sapo_v", "sapo_q")))
    targets = Targets(
        *(data[k].values() for k in ("advantages", "returns", "sapo_q_targets", "sapo_starts", "sapo_ends"))
    )
    loss, terms = compute_sapo_loss(
        current,
        old,
        targets,
        data["response_mask"].values(),
        config,
        num_tokens=data["batch_num_tokens"],
        num_turns=data["sapo_num_turns"],
    )
    dp_size = data["dp_size"]
    return loss * dp_size, {name: Metric("sum", value * dp_size) for name, value in terms.items()}
