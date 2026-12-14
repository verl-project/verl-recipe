# Architecture and implementation map

BiDiRL extends the pinned v0.8.0 Fully Async runtime. It does not replace veRL's
whole trainer loop or patch the core repository.

| Boundary | Concrete entry points |
| --- | --- |
| Initialization | `BiDiRLTaskRunner._initialize_components`, `_initialize_bidirl`, `_create_trainer`, `_create_rollouter` in `main.py` |
| Version/source contracts | `verify_source_checkout`, `validate_runtime` in `compat/v080/contracts.py` |
| Forward borrowing | `BiDiRLTrainer._get_samples_from_queue`, `BiDiRLRollouter.activate_borrowed_replicas`, `revoke_borrowed_replicas` |
| Reverse borrowing | `BiDiRLTrainer._update_actor`, `BiDiRLRollouter.begin_trainer_borrow`, `end_trainer_borrow` |
| Serving lifecycle | `BiDiRLVLLMReplica.sleep_for_auxiliary`, `wake_after_auxiliary`, backed by `BiDiRLVLLMHttpServer` |
| Cross-pool transport | `_BiDiRLSyncMixin.bidirl_sync_parameters`, `_merge_paired_gradients`, `_train_partition` |
| Admission | `BiDiRLTrainer._admit`, `BidirectionalCoordinator.decide`, `AdmissionPolicy` |
| Batch partition | `find_divisible_tail` and nested-tensor-aware selection in the trainer |

The reverse lifecycle is pause → drain → remove serving endpoints → sleep →
load auxiliary workers → synchronize parameters → paired training → offload →
wake → restore serving. Only the Primary calls `optimizer_step`.

For each FSDP shard, primary replica 0 broadcasts weights to every auxiliary
replica. Auxiliary replica 0 broadcasts its pool-averaged gradient shard to
every primary replica. Static token-mean splits weight gradients by each
pool's share of valid tokens. Sequence-mean splits use the logical
mini-batch size on both pools and add the gradients directly. Dynamic
chunks use the logical mini-batch token count for token-mean as well.

`runtime/` contains pure queue, lease, staleness, recovery and telemetry
contracts. Upstream Fully Async remains the actual base data plane. Contract
tests and lifecycle wrappers must not be interpreted as general fault tolerance.

See [RFC_en.md](RFC_en.md#review-gates) for the explicit runtime review gates.
