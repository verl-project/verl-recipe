# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from verl_tpr import ring


def test_aggregate_cp_loss_uses_a_common_collective_dtype(monkeypatch):
    reduced_dtypes = []

    def record_all_reduce(value, *, op, group):
        reduced_dtypes.append(value.dtype)

    monkeypatch.setattr(ring.dist, "all_reduce", record_all_reduce)
    runtime = ring.TPREngineCPRuntime(group=object(), ring=None, size=2, rank=0)

    active_loss = torch.tensor(1.0, dtype=torch.float32)
    empty_shard_loss = torch.tensor(0.0, dtype=torch.bfloat16)
    ring.aggregate_cp_loss(active_loss, active_loss, runtime)
    ring.aggregate_cp_loss(empty_shard_loss, empty_shard_loss, runtime)

    assert reduced_dtypes == [torch.float32, torch.float32]
