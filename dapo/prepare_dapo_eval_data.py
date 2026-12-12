#!/usr/bin/env python3
# Copyright (c) 2026 Google LLC. All rights reserved.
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
"""Prepare deduplicated DAPO-Math-17k training and 3-set math evaluation parquets for verl.

Generates uniform-schema Parquet datasets for Qwen3.5-35B-A3B-Base (native DAPO ``Answer:``
prompt, pass-through template) and optionally Qwen3.5-35B-A3B Instruct (``\\boxed{}`` prompt):

  Base (``--variant base`` or ``both``):
    - dapo_math_17k/train_base.parquet     (17,398 deduplicated rows, data_source="math_dapo")
    - dapo_eval/aime2025_x16_base.parquet  (480 rows = 30 x 16, data_source="aime25")
    - dapo_eval/aime2024_x16_base.parquet  (480 rows = 30 x 16, data_source="aime24")
    - dapo_eval/math500_base.parquet       (500 rows, data_source="math" -> math_dapo verifier)

  Instruct (``--variant instruct`` or ``both``):
    - dapo_math_17k/train.parquet          (17,398 deduplicated rows, data_source="math_dapo")
    - dapo_eval/aime2025_x16.parquet       (480 rows = 30 x 16, data_source="aime25")
    - dapo_eval/aime2024_x16.parquet       (480 rows = 30 x 16, data_source="aime24")
    - dapo_eval/math500.parquet            (500 rows, data_source="HuggingFaceH4/MATH-500")

Writes ``dataset_sha_manifest.json`` and validates schema alignment via
``datasets.concatenate_datasets``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import datasets
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PINNED_DATASETS = {
    "dapo_math_17k": {
        "repo_id": "BytedTsinghua-SIA/DAPO-Math-17k",
        "revision": "65877096c24ffa7abc4e4fa5edb95cf3413a5674",
        "role": "train",
        "data_source": "math_dapo",
    },
    "math_ai_aime25": {
        "repo_id": "math-ai/aime25",
        "revision": "563bb8404243c5f09de6ec262f2db674fe5bce9b",
        "role": "eval_aime25",
        "data_source": "aime25",
    },
    "h4_aime_2024": {
        "repo_id": "HuggingFaceH4/aime_2024",
        "revision": "2fe88a2f1091d5048c0f36abc874fb997b3dd99a",
        "role": "eval_aime24",
        "data_source": "aime24",
    },
    "h4_math_500": {
        "repo_id": "HuggingFaceH4/MATH-500",
        "revision": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        "role": "eval_math500",
        "data_source": "HuggingFaceH4/MATH-500",
        "data_source_base": "math",
    },
}

DAPO_PREFIX = (
    "Solve the following math problem step by step. The last line of your response "
    "should be of the form Answer: $Answer (without quotes) where $Answer is the "
    "answer to the problem.\n\n"
)
DAPO_SUFFIX = '\n\nRemember to put your answer on its own line after "Answer:".'
INSTRUCT_SUFFIX = "Let's think step by step and output the final answer within \\boxed{}."

UNIFORM_SCHEMA = pa.schema(
    [
        ("data_source", pa.string()),
        (
            "prompt",
            pa.list_(
                pa.struct(
                    [
                        ("role", pa.string()),
                        ("content", pa.string()),
                    ]
                )
            ),
        ),
        ("ability", pa.string()),
        (
            "reward_model",
            pa.struct(
                [
                    ("style", pa.string()),
                    ("ground_truth", pa.string()),
                ]
            ),
        ),
        (
            "extra_info",
            pa.struct(
                [
                    ("split", pa.string()),
                    ("index", pa.int64()),
                    ("uid", pa.string()),
                    ("problem_id", pa.string()),
                    ("repeat_idx", pa.int64()),
                    ("raw_problem", pa.string()),
                    ("raw_answer", pa.string()),
                ]
            ),
        ),
    ]
)


def format_instruct_prompt(raw_problem: str) -> str:
    return f"{raw_problem.strip()}\n\n{INSTRUCT_SUFFIX}"


def format_base_prompt(raw_problem: str) -> str:
    return f"{DAPO_PREFIX}{raw_problem}{DAPO_SUFFIX}"


def make_row(
    *,
    data_source: str,
    prompt_content: str,
    ground_truth: str,
    split: str,
    index: int,
    uid: str,
    problem_id: str,
    repeat_idx: int,
    raw_problem: str,
    raw_answer: str,
) -> dict:
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": prompt_content}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {
            "split": split,
            "index": int(index),
            "uid": uid,
            "problem_id": problem_id,
            "repeat_idx": int(repeat_idx),
            "raw_problem": raw_problem,
            "raw_answer": raw_answer,
        },
    }


def write_parquet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=UNIFORM_SCHEMA)
    pq.write_table(table, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw_datasets(raw_dir: Path, download: bool) -> None:
    if not download:
        return
    from huggingface_hub import snapshot_download

    for key, spec in PINNED_DATASETS.items():
        snapshot_download(
            repo_id=spec["repo_id"],
            repo_type="dataset",
            revision=spec["revision"],
            local_dir=str(raw_dir / key),
        )


def build_dapo_train(raw_dir: Path) -> tuple[list[dict], list[dict], dict]:
    src = raw_dir / "dapo_math_17k" / "data" / "dapo-math-17k.parquet"
    df = pd.read_parquet(src)
    raw_total_rows = len(df)

    # Raw DAPO-Math-17k tiles 17,917 items 100x (1,791,700 rows).
    # Epoch 1 contains all 17,917 unique extra_info.index entries and all 17,398 unique prompts.
    df_ep1 = df.iloc[:17917].copy()
    assert df_ep1["extra_info"].apply(lambda x: x["index"]).nunique() == 17917

    inst_rows: list[dict] = []
    base_rows: list[dict] = []
    seen_prompts: dict[str, str] = {}
    duplicate_prompt_rows = 0
    conflicting_gt_prompts = 0

    for _, row in df_ep1.iterrows():
        orig_prompt = row["prompt"][0]["content"]
        orig_gt = str(row["reward_model"]["ground_truth"]).strip()
        orig_idx = str(row["extra_info"]["index"])

        assert orig_prompt.startswith(DAPO_PREFIX), f"Unexpected prefix for {orig_idx}"
        assert orig_prompt.endswith(DAPO_SUFFIX), f"Unexpected suffix for {orig_idx}"
        raw_problem = orig_prompt[len(DAPO_PREFIX) : -len(DAPO_SUFFIX)]

        if raw_problem in seen_prompts:
            duplicate_prompt_rows += 1
            if seen_prompts[raw_problem] != orig_gt:
                conflicting_gt_prompts += 1
            continue
        seen_prompts[raw_problem] = orig_gt

        base_prompt = format_base_prompt(raw_problem)
        assert base_prompt == orig_prompt, f"Base prompt roundtrip mismatch for {orig_idx}"

        seq_idx = len(inst_rows)
        uid = f"dapo_{orig_idx}"

        inst_rows.append(
            make_row(
                data_source="math_dapo",
                prompt_content=format_instruct_prompt(raw_problem),
                ground_truth=orig_gt,
                split="train",
                index=seq_idx,
                uid=uid,
                problem_id=orig_idx,
                repeat_idx=0,
                raw_problem=raw_problem,
                raw_answer=orig_gt,
            )
        )
        base_rows.append(
            make_row(
                data_source="math_dapo",
                prompt_content=base_prompt,
                ground_truth=orig_gt,
                split="train",
                index=seq_idx,
                uid=uid,
                problem_id=orig_idx,
                repeat_idx=0,
                raw_problem=raw_problem,
                raw_answer=orig_gt,
            )
        )

    assert len(inst_rows) == 17398
    stats = {
        "raw_total_rows": raw_total_rows,
        "epoch1_rows": len(df_ep1),
        "dedup_unique_prompt_rows": len(inst_rows),
        "dropped_duplicate_prompt_rows": duplicate_prompt_rows,
        "conflicting_gt_duplicate_rows": conflicting_gt_prompts,
    }
    return inst_rows, base_rows, stats


def build_aime25(raw_dir: Path, repeats: int = 16) -> tuple[list[dict], list[dict], dict]:
    ma_path = raw_dir / "math_ai_aime25" / "test.jsonl"
    with open(ma_path) as f:
        ma_items = [json.loads(line) for line in f if line.strip()]
    assert len(ma_items) == 30, f"Expected 30 AIME25 problems, got {len(ma_items)}"

    inst_rows: list[dict] = []
    base_rows: list[dict] = []
    for r in range(repeats):
        for item in ma_items:
            raw_problem = item["problem"].strip()
            raw_answer = str(item["answer"]).strip()
            gt = str(int(raw_answer))
            problem_id = str(item["id"])
            seq_idx = len(inst_rows)
            uid = f"aime25_{problem_id}_r{r}"

            inst_rows.append(
                make_row(
                    data_source="aime25",
                    prompt_content=format_instruct_prompt(raw_problem),
                    ground_truth=gt,
                    split="test",
                    index=seq_idx,
                    uid=uid,
                    problem_id=problem_id,
                    repeat_idx=r,
                    raw_problem=raw_problem,
                    raw_answer=raw_answer,
                )
            )
            base_rows.append(
                make_row(
                    data_source="aime25",
                    prompt_content=format_base_prompt(raw_problem),
                    ground_truth=gt,
                    split="test",
                    index=seq_idx,
                    uid=uid,
                    problem_id=problem_id,
                    repeat_idx=r,
                    raw_problem=raw_problem,
                    raw_answer=raw_answer,
                )
            )

    assert len(inst_rows) == 30 * repeats
    stats = {"unique_problems": 30, "repeats": repeats, "total_rows": len(inst_rows)}
    return inst_rows, base_rows, stats


def build_aime24(raw_dir: Path, repeats: int = 16) -> tuple[list[dict], list[dict], dict]:
    src = raw_dir / "h4_aime_2024" / "data" / "train-00000-of-00001.parquet"
    df = pd.read_parquet(src)
    assert len(df) == 30, f"Expected 30 AIME24 problems, got {len(df)}"

    items = df.to_dict(orient="records")
    normalized_leading_zeros = []
    for item in items:
        raw_ans = str(item["answer"]).strip()
        norm_ans = str(int(raw_ans))
        if raw_ans != norm_ans:
            normalized_leading_zeros.append({"id": str(item["id"]), "raw": raw_ans, "normalized": norm_ans})

    inst_rows: list[dict] = []
    base_rows: list[dict] = []
    for r in range(repeats):
        for item in items:
            raw_problem = str(item["problem"]).strip()
            raw_answer = str(item["answer"]).strip()
            # Normalize leading zeros (e.g. "025" -> "25") so math_dapo exact string match succeeds.
            gt = str(int(raw_answer))
            problem_id = str(item["id"])
            seq_idx = len(inst_rows)
            uid = f"aime24_{problem_id}_r{r}"

            inst_rows.append(
                make_row(
                    data_source="aime24",
                    prompt_content=format_instruct_prompt(raw_problem),
                    ground_truth=gt,
                    split="test",
                    index=seq_idx,
                    uid=uid,
                    problem_id=problem_id,
                    repeat_idx=r,
                    raw_problem=raw_problem,
                    raw_answer=raw_answer,
                )
            )
            base_rows.append(
                make_row(
                    data_source="aime24",
                    prompt_content=format_base_prompt(raw_problem),
                    ground_truth=gt,
                    split="test",
                    index=seq_idx,
                    uid=uid,
                    problem_id=problem_id,
                    repeat_idx=r,
                    raw_problem=raw_problem,
                    raw_answer=raw_answer,
                )
            )

    assert len(inst_rows) == 30 * repeats
    stats = {
        "unique_problems": 30,
        "repeats": repeats,
        "total_rows": len(inst_rows),
        "normalized_leading_zero_answers": normalized_leading_zeros,
    }
    return inst_rows, base_rows, stats


def build_math500(raw_dir: Path) -> tuple[list[dict], list[dict], dict]:
    src = raw_dir / "h4_math_500" / "test.jsonl"
    with open(src) as f:
        items = [json.loads(line) for line in f if line.strip()]
    assert len(items) == 500, f"Expected 500 MATH-500 problems, got {len(items)}"

    inst_rows: list[dict] = []
    base_rows: list[dict] = []
    for i, item in enumerate(items):
        raw_problem = str(item["problem"]).strip()
        raw_answer = str(item["answer"]).strip()
        assert raw_answer, f"Empty MATH-500 answer at index {i}"
        problem_id = str(item["unique_id"])
        uid = f"math500_{i}"

        inst_rows.append(
            make_row(
                data_source="HuggingFaceH4/MATH-500",
                prompt_content=format_instruct_prompt(raw_problem),
                ground_truth=raw_answer,
                split="test",
                index=i,
                uid=uid,
                problem_id=problem_id,
                repeat_idx=0,
                raw_problem=raw_problem,
                raw_answer=raw_answer,
            )
        )
        base_rows.append(
            make_row(
                # Route to verl's math_dapo verifier under the val-core/math metric.
                data_source="math",
                prompt_content=format_base_prompt(raw_problem),
                ground_truth=raw_answer,
                split="test",
                index=i,
                uid=uid,
                problem_id=problem_id,
                repeat_idx=0,
                raw_problem=raw_problem,
                raw_answer=raw_answer,
            )
        )

    assert len(inst_rows) == 500
    stats = {"unique_problems": 500, "repeats": 1, "total_rows": len(inst_rows)}
    return inst_rows, base_rows, stats


def main() -> None:
    default_home = Path.home() / "verl" / "data"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--raw-dir",
        default=str(default_home / "raw"),
        help="Directory containing pinned raw Hugging Face dataset snapshots.",
    )
    ap.add_argument(
        "--out-data-dir",
        default=str(default_home),
        help="Output data directory (writes dapo_math_17k/ and dapo_eval/ beneath it).",
    )
    ap.add_argument(
        "--variant",
        choices=("base", "instruct", "both"),
        default="base",
        help="Prompt variant(s) to write (default: base).",
    )
    ap.add_argument(
        "--aime-repeats",
        type=int,
        default=16,
        help="Number of stochastic evaluation repeats per AIME problem (default: 16).",
    )
    ap.add_argument("--download", action="store_true", help="Download pinned HF datasets first.")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    out_data_dir = Path(args.out_data_dir)
    ensure_raw_datasets(raw_dir, args.download)

    dapo_inst, dapo_base, dapo_stats = build_dapo_train(raw_dir)
    a25_inst, a25_base, a25_stats = build_aime25(raw_dir, repeats=args.aime_repeats)
    a24_inst, a24_base, a24_stats = build_aime24(raw_dir, repeats=args.aime_repeats)
    m500_inst, m500_base, m500_stats = build_math500(raw_dir)

    outputs: dict[str, list[dict]] = {}
    if args.variant in ("base", "both"):
        outputs.update(
            {
                "dapo_math_17k/train_base.parquet": dapo_base,
                "dapo_eval/aime2025_x16_base.parquet": a25_base,
                "dapo_eval/aime2024_x16_base.parquet": a24_base,
                "dapo_eval/math500_base.parquet": m500_base,
            }
        )
    if args.variant in ("instruct", "both"):
        outputs.update(
            {
                "dapo_math_17k/train.parquet": dapo_inst,
                "dapo_eval/aime2025_x16.parquet": a25_inst,
                "dapo_eval/aime2024_x16.parquet": a24_inst,
                "dapo_eval/math500.parquet": m500_inst,
            }
        )

    file_records = {}
    for rel, rows in outputs.items():
        path = out_data_dir / rel
        write_parquet(rows, path)
        tbl = pq.read_table(path)
        assert tbl.schema.equals(UNIFORM_SCHEMA), f"Schema mismatch in {rel}"
        file_records[rel] = {
            "rows": len(rows),
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        print(f"WROTE {rel}: rows={len(rows)} size={path.stat().st_size} sha256={file_records[rel]['sha256'][:16]}...")

    eval_groups = []
    if args.variant in ("base", "both"):
        eval_groups.append(
            (
                "base",
                [
                    "dapo_eval/aime2025_x16_base.parquet",
                    "dapo_eval/aime2024_x16_base.parquet",
                    "dapo_eval/math500_base.parquet",
                ],
            )
        )
    if args.variant in ("instruct", "both"):
        eval_groups.append(
            (
                "instruct",
                [
                    "dapo_eval/aime2025_x16.parquet",
                    "dapo_eval/aime2024_x16.parquet",
                    "dapo_eval/math500.parquet",
                ],
            )
        )

    expected_eval_rows = 2 * 30 * args.aime_repeats + 500
    for variant_name, rel_paths in eval_groups:
        dsets = [datasets.load_dataset("parquet", data_files=str(out_data_dir / r))["train"] for r in rel_paths]
        concat = datasets.concatenate_datasets(dsets)
        assert len(concat) == expected_eval_rows
        print(f"VERIFIED datasets.concatenate_datasets ({variant_name} 3-set eval): {len(concat)} rows OK")

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pinned_datasets": PINNED_DATASETS,
        "preprocessing_stats": {
            "dapo_math_17k": dapo_stats,
            "aime25": a25_stats,
            "aime24": a24_stats,
            "math500": m500_stats,
        },
        "files": file_records,
    }
    manifest_path = out_data_dir / "dataset_sha_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"WROTE {manifest_path}")


if __name__ == "__main__":
    main()
