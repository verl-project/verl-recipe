# Copyright 2026 Individual Contributor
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

"""Stream safetensors directly into FP32 CPU FSDP shards, without GPU staging."""

import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor, Shard

from .embedding import ChunkedEmbedding


def _unique_keys(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate checkpoint index key: {key}")
        result[key] = value
    return result


def _local_file(root, name):
    """Allow flat checkpoint files and the Hub's snapshots/<revision> -> blobs layout."""
    if not isinstance(name, str) or not name or Path(name).name != name or "\\" in name or ":" in name:
        raise ValueError(f"Invalid checkpoint filename: {name!r}")
    path = (root / name).resolve()
    if path.parent != root and not (root.parent.name == "snapshots" and path.parent == root.parent.parent / "blobs"):
        raise ValueError(f"Checkpoint file outside the model directory: {name!r}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


class SafeTensorRows:
    def __init__(self, directory, *, text_only=False):
        self.directory = Path(directory).resolve()
        index = self.directory / "model.safetensors.index.json"
        declared = None
        if index.exists() or index.is_symlink():
            data = json.loads(_local_file(self.directory, index.name).read_text(), object_pairs_hook=_unique_keys)
            declared = data.get("weight_map") if isinstance(data, dict) else None
            if (
                not isinstance(declared, dict)
                or not declared
                or not all(isinstance(name, str) and name.endswith(".safetensors") for name in declared.values())
            ):
                raise ValueError("Expected a nonempty safetensors weight_map")
            filenames = set(declared.values())
        else:
            filenames = {"model.safetensors"}

        # Inspect each file once. The table may have many more source shards than training chunks.
        self.files, self._sources, self._headers = {}, {}, {}
        self._parts, self._experts = {}, {}
        for filename in sorted(filenames):
            path = _local_file(self.directory, filename)
            with safe_open(path, framework="pt", device="cpu") as handle:
                for raw in handle.keys():
                    if declared is not None and declared.get(raw) != filename:
                        raise ValueError(f"Checkpoint index disagrees with {filename} for {raw}")
                    key = raw
                    if text_only and raw.startswith("model.language_model."):
                        key = "model." + raw.removeprefix("model.language_model.")
                    if key in self.files:
                        raise ValueError(f"Ambiguous text checkpoint key: {key}")
                    self.files[key] = filename
                    self._sources[key] = path, raw
                    view = handle.get_slice(raw)
                    self._headers[key] = tuple(view.get_shape()), view.get_dtype()
                    if match := re.fullmatch(r"(.*\.)?shard_([^.]+)\.weight", key):
                        self._parts.setdefault((match[1] or "") + "weight", []).append(key)
                    if match := re.fullmatch(r"(.*mlp\.experts)\.[^.]+\.(gate|up|down)_proj\.weight", key):
                        self._experts.setdefault(match[1], set()).add(key)
        if declared is not None and len(self.files) != len(declared):
            raise ValueError("Checkpoint index refers to missing tensors")

    def shape(self, key):
        return self._headers[key][0]

    def read(self, key, start, end):
        shape = self.shape(key)
        if not 0 <= start <= end <= (shape[0] if shape else 0):
            raise ValueError(f"Row interval outside {key}: [{start}, {end})")
        path, raw = self._sources[key]
        with safe_open(path, framework="pt", device="cpu") as handle:
            return handle.get_slice(raw)[start:end] if shape else handle.get_tensor(raw)

    def embedding_parts(self, key):
        parts = self._parts.get(key)
        if not parts:
            if key not in self.files:
                raise KeyError(f"Missing checkpoint tensor {key}")
            return [key]
        if key in self.files:
            raise ValueError(f"Ambiguous whole and split table for {key}")
        stem = key.removesuffix("weight") + "shard_"
        ordered = [f"{stem}{i}.weight" for i in range(len(parts))]
        if set(parts) != set(ordered):
            raise ValueError(f"Non-contiguous numbered shards for {key}")
        if len({self._headers[part][1] for part in parts}) != 1:
            raise ValueError(f"Mixed source dtypes for {key}")
        return ordered

    def copy_rows(self, target, key, start, *, row_bytes=32 * 1024**2):
        """Concatenated HF embedding shards can have different row counts."""
        parts = self.embedding_parts(key)
        if target.ndim == 0 or start < 0 or row_bytes <= 0:
            raise ValueError(f"Invalid row request for {key}")
        cursor = 0
        end = start + target.shape[0]
        for part in parts:
            shape = self.shape(part)
            if not shape or shape[1:] != tuple(target.shape[1:]):
                raise ValueError(f"Shape mismatch for {part}: {shape}, target {tuple(target.shape)}")
            count = shape[0]
            lo, hi = max(start, cursor), min(end, cursor + count)
            if hi > lo:
                rows_per_copy = max(1, row_bytes // max(1, target[0].numel() * target.element_size()))
                for begin in range(lo, hi, rows_per_copy):
                    stop = min(hi, begin + rows_per_copy)
                    target[begin - start : stop - start].copy_(self.read(part, begin - cursor, stop - cursor))
            cursor += count
        if end > cursor:
            raise ValueError(f"Row interval outside {key}: [{start}, {end})")

    def copy_parameter(self, target, key, shape, offset):
        # Transformers save_pretrained can split fused 3D expert tensors into per-expert matrices.
        prefix, _, proj = key.rpartition(".")
        if prefix in self._experts and proj in {"gate_up_proj", "down_proj"}:
            names = ("gate", "up") if proj == "gate_up_proj" else ("down",)
            if key in self.files or len(shape) != 3 or shape[1] % len(names):
                raise ValueError(f"Ambiguous or invalid fused expert tensor: {key}")
            expected = {f"{prefix}.{i}.{p}_proj.weight" for i in range(shape[0]) for p in ("gate", "up", "down")}
            if self._experts[prefix] != expected:
                raise ValueError(f"Incomplete or unexpected split expert tensors for {prefix}")
            matrix = (shape[1] // len(names), shape[2])
            for i in range(shape[0]):
                for j, name in enumerate(names):
                    source = f"{prefix}.{i}.{name}_proj.weight"
                    self._validate_weight(source, matrix)
                    if offset <= i < offset + len(target):
                        self.copy_rows(target[i - offset].chunk(len(names), dim=0)[j], source, 0)
            return
        self._validate_weight(key, shape)
        if shape:
            self.copy_rows(target, key, offset)
        else:
            target.copy_(self.read(key, 0, 0))

    def _validate_weight(self, key, shape):
        if self.shape(key) != tuple(shape) or self._headers[key][1] not in {"F32", "BF16", "F16"}:
            raise ValueError(f"Checkpoint shape mismatch or unsupported weight dtype for {key}")


def _local_rows(parameter):
    if not isinstance(parameter, DTensor):
        return parameter, 0
    if parameter.ndim == 0 or len(parameter.placements) != 1 or parameter.placements[0] != Shard(0):
        raise ValueError("Row streaming initialization currently requires 1D FSDP with Shard(0)")
    world = parameter.device_mesh.size()
    rank = parameter.device_mesh.get_local_rank()
    rows_per_rank = (parameter.shape[0] + world - 1) // world
    return parameter.to_local(), min(parameter.shape[0], rank * rows_per_rank)


@torch.no_grad()
def load_cpu_shards(model, directory, *, buffer_device):
    """Materialize only local FP32 shards after fully_shard, before optimizer construction."""
    if torch.device(buffer_device).type == "meta":
        raise ValueError("Expected a materialized buffer device")
    reader = SafeTensorRows(directory, text_only=not hasattr(getattr(model, "model", None), "language_model"))
    chunks = {}
    for path, module in model.named_modules():
        if not isinstance(module, ChunkedEmbedding):
            continue
        key = f"{path}.weight" if path else "weight"
        rows = 0
        for part in reader.embedding_parts(key):
            shape = reader.shape(part)
            if len(shape) != 2 or not shape[0] or shape[1] != module.embedding_dim:
                raise ValueError(f"Checkpoint shape mismatch for {part}")
            reader._validate_weight(part, shape)
            rows += shape[0]
        if rows != module.num_embeddings:
            raise ValueError(f"Checkpoint shape mismatch for {key}")
        for i, shard in enumerate(module.chunks):
            chunks[id(shard.weight)] = key, i * module.chunk_rows

    # Preserve parameter aliases. Publish only after every local shard and buffer has loaded.
    loaded = {}
    for name, parameter in model.named_parameters():
        if not parameter.is_meta:
            raise ValueError("Streaming loader expects meta-initialized parameters")
        # empty_like keeps DTensor placement without staging the shard on the mesh device.
        tensor = torch.empty_like(parameter, dtype=torch.float32, device="cpu")
        local, offset = _local_rows(tensor)
        if id(parameter) in chunks:
            key, first_row = chunks[id(parameter)]
            reader.copy_rows(local, key, first_row + offset)
        else:
            reader.copy_parameter(local, name, parameter.shape, offset)
        loaded[id(parameter)] = torch.nn.Parameter(tensor, requires_grad=parameter.requires_grad)

    buffers = []
    for module_name, module in model.named_modules():
        for name, buffer in module._buffers.items():
            if buffer is None:
                continue
            key = f"{module_name}.{name}" if module_name else name
            if name not in module._non_persistent_buffers_set:
                shape = reader.shape(key)
                if shape != tuple(buffer.shape):
                    raise ValueError(f"Checkpoint shape mismatch for {key}")
                buffer = reader.read(key, 0, shape[0] if shape else 0).to(buffer.dtype)
            if buffer.is_meta:
                raise ValueError(f"Non-checkpoint buffer {key} is still meta; construct it on CPU")
            buffers.append((module, name, buffer.to(buffer_device)))

    for module in model.modules():
        for name, parameter in module._parameters.items():
            if parameter is not None:
                module._parameters[name] = loaded[id(parameter)]
    for module, name, buffer in buffers:
        module._buffers[name] = buffer
