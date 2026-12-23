"""v0.8.0 worker extensions for cross-pool auxiliary backpropagation."""

import socket
from contextlib import ExitStack

import torch

from bidirl.runtime.telemetry import record_duration
from bidirl.trainer.gradient_sync import ParameterSpec
from bidirl.trainer.param_sync import GroupMember, WorkerMesh
from verl.experimental.separation.engine_workers import DetachActorWorker
from verl.single_controller.base.decorator import (
    Dispatch,
    collect_all_to_all,
    make_nd_compute_dataproto_dispatch_fn,
    register,
)
from verl.utils import tensordict_utils as tu
from verl.utils.device import get_device_name, get_torch_device
from verl.utils.distributed import stateless_init_process_group
from verl.utils.tensordict_utils import maybe_fix_3d_position_ids

_TRAIN_DISPATCH = make_nd_compute_dataproto_dispatch_fn(mesh_name="actor") | {"collect_fn": collect_all_to_all}


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = None
    if DTensor is not None and isinstance(tensor, DTensor):
        return tensor.to_local()
    return tensor


class _BiDiRLSyncMixin:
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def bidirl_mesh_metadata(self) -> WorkerMesh:
        engine = self.actor.engine
        mesh = engine.device_mesh
        coordinate = mesh.get_coordinate()
        if coordinate is None or mesh.mesh_dim_names not in {("fsdp",), ("ddp", "fsdp")}:
            raise ValueError("BiDiRL requires a veRL FSDP or HSDP mesh")
        replica_id, shard_id = (0, coordinate[0]) if mesh.ndim == 1 else coordinate
        num_replicas, shard_size = (1, mesh.shape[0]) if mesh.ndim == 1 else mesh.shape
        parameters = []
        for name, parameter in engine.module.named_parameters():
            local = _local_tensor(parameter)
            parameters.append(ParameterSpec(name, tuple(local.shape), str(local.dtype)))
        address = self._get_node_ip().strip("[]")
        # Reserve the port until this worker is ready to become a TCPStore server.
        self._bidirl_peer_socket = socket.socket(socket.AF_INET6 if ":" in address else socket.AF_INET)
        self._bidirl_peer_socket.bind((address, 0))
        return WorkerMesh(
            torch.distributed.get_rank(),
            torch.distributed.get_world_size(),
            replica_id,
            shard_id,
            num_replicas,
            shard_size,
            address,
            self._bidirl_peer_socket.getsockname()[1],
            tuple(parameters),
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def bidirl_init_peer_groups(
        self, weights: dict[int, GroupMember], gradients: dict[int, GroupMember], is_primary: bool
    ) -> None:
        self._bidirl_is_primary = is_primary
        rank = torch.distributed.get_rank()

        def init(member: GroupMember | None):
            if member is None:
                return None
            if member.rank == 0:
                self._bidirl_peer_socket.close()
            return stateless_init_process_group(
                member.address, member.port, member.rank, member.world_size, get_torch_device().current_device()
            )

        try:
            self._bidirl_weight_group = init(weights.get(rank))
            self._bidirl_grad_group = init(gradients.get(rank))
        finally:
            self._bidirl_peer_socket.close()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def bidirl_sync_parameters(self):
        group = self._bidirl_weight_group
        if group is None:
            return
        device = get_torch_device()
        stream = device.current_stream()
        engine = self.actor.engine
        restore_offload = self._bidirl_is_primary and getattr(engine, "is_param_offload_enabled", False)
        if restore_offload:
            engine.to(get_device_name(), model=True, optimizer=False, grad=False)
        try:
            with torch.no_grad():
                for parameter in engine.module.parameters():
                    local = _local_tensor(parameter)
                    if local.numel() == 0:
                        continue
                    payload = local.contiguous()
                    group.broadcast(payload, src=0, stream=stream)
                    if payload is not local and not self._bidirl_is_primary:
                        local.copy_(payload)
            device.synchronize()
        finally:
            if restore_offload:
                engine.to("cpu", model=True, optimizer=False, grad=False)

    def _merge_paired_gradients(self, primary_weight: float, auxiliary_weight: float) -> None:
        engine = self.actor.engine
        group = self._bidirl_grad_group
        if group is None:
            engine.optimizer_zero_grad()
            return
        device = get_torch_device()
        stream = device.current_stream()
        for parameter in engine.module.parameters():
            if not parameter.requires_grad:
                continue
            local = _local_tensor(parameter)
            gradient = parameter.grad
            if gradient is None and self._bidirl_is_primary:
                gradient = parameter.grad = torch.zeros_like(parameter)
            if local.numel() == 0:
                continue
            local_gradient = _local_tensor(gradient) if gradient is not None else None
            if self._bidirl_is_primary:
                local_gradient.mul_(primary_weight)
                payload = torch.empty_like(local, memory_format=torch.contiguous_format)
            else:
                if local_gradient is None:
                    payload = torch.zeros_like(local, memory_format=torch.contiguous_format)
                else:
                    payload = local_gradient.mul_(auxiliary_weight).contiguous()
            group.broadcast(payload, src=0, stream=stream)
            if self._bidirl_is_primary:
                local_gradient.add_(payload)
        device.synchronize()

    def _prepare_partition(self, data):
        if self.actor.loss_fn is None:
            raise RuntimeError("actor loss function is not initialized")
        maybe_fix_3d_position_ids(data)
        defaults = {
            "use_remove_padding": self.actor.model_config.get("use_remove_padding", False),
            "use_dynamic_bsz": self.actor.engine_config.use_dynamic_bsz,
            "max_token_len_per_gpu": self.actor.engine_config.max_token_len_per_gpu,
            "micro_batch_size_per_gpu": self.actor.engine_config.micro_batch_size_per_gpu,
            "use_fused_kernels": self.actor.engine_config.use_fused_kernels,
        }
        for key, value in defaults.items():
            if key not in data.keys():
                tu.assign_non_tensor(data, **{key: value})

    def _ensure_train_context(self) -> None:
        engine = self.actor.engine
        if getattr(self, "_bidirl_chunk_context", None) is not None:
            return
        # v0.8.0 clears param.grad on train_mode exit. Keep the context
        # open for this logical mini-batch so FSDP can accumulate in place.
        self._bidirl_chunk_context = ExitStack()
        try:
            self._bidirl_chunk_context.enter_context(
                engine.train_mode(disable_auto_offload=not self._bidirl_is_primary)
            )
        except BaseException:
            self._bidirl_chunk_cleanup_failed = True
            raise
        engine.optimizer_zero_grad()

    @register(dispatch_mode=_TRAIN_DISPATCH, blocking=False)
    def bidirl_accumulate_chunk(self, data) -> float:
        self._prepare_partition(data)
        self._ensure_train_context()
        engine = self.actor.engine
        logical_tokens = tu.get(data, "bidirl_logical_tokens")
        loss_fn = self.actor.loss_fn
        if logical_tokens is not None:

            def logical_batch_loss(model_output, data, dp_group=None):
                # The engine sets this field to the chunk's DP-reduced token
                # count. PPO reads it here for policy, entropy and KL losses.
                tu.assign_non_tensor(data, batch_num_tokens=logical_tokens)
                return self.actor.loss_fn(model_output=model_output, data=data, dp_group=dp_group)

            loss_fn = logical_batch_loss

        timings = {}
        with record_duration(timings, "compute_s"):
            engine.forward_backward_batch(data, loss_fn, forward_only=False)
            get_torch_device().synchronize()
        return timings["compute_s"]

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def bidirl_abort_chunks(self) -> None:
        if getattr(self, "_bidirl_chunk_cleanup_failed", False):
            raise RuntimeError("BiDiRL train context did not close successfully")
        context = getattr(self, "_bidirl_chunk_context", None)
        if context is not None:
            try:
                context.close()
            except BaseException:
                self._bidirl_chunk_cleanup_failed = True
                raise
            self._bidirl_chunk_context = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def bidirl_finish_chunks(self, *, update_lr_scheduler: bool) -> dict[str, float]:
        if getattr(self, "_bidirl_chunk_context", None) is None:
            raise RuntimeError("no active BiDiRL gradient accumulation")
        timings = dict.fromkeys(("compute_s", "grad_merge_s"), 0.0)
        engine = self.actor.engine
        try:
            with record_duration(timings, "grad_merge_s"):
                self._merge_paired_gradients(1.0, 1.0)
            if self._bidirl_is_primary:
                with record_duration(timings, "compute_s"):
                    engine.optimizer_step()
                    get_torch_device().synchronize()
                    if update_lr_scheduler:
                        engine.lr_scheduler_step()
        finally:
            self.bidirl_abort_chunks()
        return timings

    def _train_partition(self, data):
        self._prepare_partition(data)
        engine = self.actor.engine
        primary_weight = float(tu.get(data, "bidirl_primary_weight"))
        auxiliary_weight = float(tu.get(data, "bidirl_auxiliary_weight"))
        local_weight = primary_weight if self._bidirl_is_primary else auxiliary_weight
        timings = dict.fromkeys(("compute_s", "grad_merge_s"), 0.0)
        device = get_torch_device()
        self._ensure_train_context()
        try:
            if local_weight:
                with record_duration(timings, "compute_s"):
                    engine.forward_backward_batch(data, self.actor.loss_fn, forward_only=False)
                    device.synchronize()
            if primary_weight or auxiliary_weight:
                with record_duration(timings, "grad_merge_s"):
                    self._merge_paired_gradients(primary_weight, auxiliary_weight)
            if self._bidirl_is_primary:
                with record_duration(timings, "compute_s"):
                    if primary_weight or auxiliary_weight:
                        engine.optimizer_step()
                        device.synchronize()
                    if tu.get(data, "bidirl_update_lr_scheduler"):
                        engine.lr_scheduler_step()
        finally:
            self.bidirl_abort_chunks()
        return timings


class BiDiRLAuxiliaryActorWorker(_BiDiRLSyncMixin, DetachActorWorker):
    """Actor worker that can accumulate gradients but cannot step an optimizer."""

    @register(dispatch_mode=_TRAIN_DISPATCH, blocking=False)
    def bidirl_train_partition(self, data):
        return self._train_partition(data)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def bidirl_offload(self):
        self.to("cpu", model=True, optimizer=False, grad=True)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def bidirl_load(self):
        self.to("device", model=True, optimizer=False, grad=True)


class BiDiRLPrimaryActorWorker(_BiDiRLSyncMixin, DetachActorWorker):
    """Primary actor is the sole owner of optimizer and version advancement."""

    @register(dispatch_mode=_TRAIN_DISPATCH, blocking=False)
    def bidirl_train_partition(self, data):
        return self._train_partition(data)
