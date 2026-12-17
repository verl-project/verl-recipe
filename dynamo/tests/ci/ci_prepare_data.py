#!/usr/bin/env python3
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

"""Build a deterministic compact GSM8K-format parquet dataset for 0.5B CI parity/perf runs."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def build_rows(n_samples: int) -> list[dict]:
    rows = []
    for idx in range(n_samples):
        a = 12 + (idx * 7) % 35
        b = 5 + (idx * 3) % 19
        c = 3 + (idx * 5) % 11
        ans = a * b + c
        question = (
            f"A store sells notebooks in packs of {b}. Maria buys {a} packs and then receives "
            f"{c} bonus notebooks. How many notebooks does Maria have in total? "
            "Show your reasoning step by step and write the final integer after ####."
        )
        rows.append(
            {
                "data_source": "openai/gsm8k",
                "prompt": [{"role": "user", "content": question}],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": str(ans)},
                "extra_info": {"split": "ci", "index": idx},
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--train-samples", type=int, default=128)
    parser.add_argument("--val-samples", type=int, default=16)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "train.parquet"
    val_path = args.out_dir / "val.parquet"
    pd.DataFrame(build_rows(args.train_samples)).to_parquet(train_path, index=False)
    pd.DataFrame(build_rows(args.val_samples)).to_parquet(val_path, index=False)
    print(f"Wrote {train_path} ({args.train_samples} rows) and {val_path} ({args.val_samples} rows)")


if __name__ == "__main__":
    main()
