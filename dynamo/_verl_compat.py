# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

"""Compatibility shims across verl v0.10.0 and post-PR #8978 verl main."""

from __future__ import annotations

try:
    from verl.utils.misc.config import omega_conf_to_dataclass
except ModuleNotFoundError:
    from verl.utils.config import omega_conf_to_dataclass

try:
    from verl.utils.distributed.device import get_device_id, get_device_name, is_npu_available
except ModuleNotFoundError:
    from verl.utils.device import get_device_id, get_device_name, is_npu_available

try:
    from verl.utils.distributed.net_utils import is_valid_ipv6_address
except ModuleNotFoundError:
    from verl.utils.net_utils import is_valid_ipv6_address

__all__ = [
    "get_device_id",
    "get_device_name",
    "is_npu_available",
    "is_valid_ipv6_address",
    "omega_conf_to_dataclass",
]
