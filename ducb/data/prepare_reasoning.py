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

"""Prepare Reasoning data using the experiment notebook prompts.

Download and verify the selected SEC splits or use local files with --input-dir.
"""

import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter
from io import BytesIO
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SEC_REVISION = "12729ee389cb96cecc05379c6befffe7b226b0d5"
SEC_URL = f"https://raw.githubusercontent.com/ServiceNow/sec/{SEC_REVISION}/data/combined"
SEC_SHA256 = {
    "test_arc.parquet": "3466e35a68319c0b00902f4aa61c3f7f48cf3eefc479b041812b2e41a59e6b40",
    "test_countdown.parquet": "6ab7ec69e3e84e9cb68351c2a047f11c33d073f842473525ca88c4ecfe026c2c",
    "test_zebra.parquet": "0a162980869aaac89b34c2f36a9a59fc8918f3e04ceacb4703ac063d87191288",
    "train_arc.parquet": "526b4eecb17bcedf09448d25b9404f65614f0b8d68945a8ad7f561f74d8e2234",
    "train_countdown.parquet": "573af9601f9ea9ed26d22d17dfda11955cfe9bdbc898f2b271c2a15b908ba705",
    "train_zebra.parquet": "0d4c510754f56d2956b3ef858dc0d272fdaa127db4d4f5c70bf377bdc71c51bb",
}

SYSTEM_PROMPT = (
    "You are a precise problem solver. Solve the task carefully.\n\n"
    "Always follow these rules:\n"
    "- Think briefly if needed, but keep reasoning concise.\n"
    "- Put your final answer inside \\boxed{}.\n"
    "- The boxed answer must contain only the final result, with no explanation."
)


def clean_question_text(question: str) -> str:
    """
    Convert the original ARC-style question into a cleaner user prompt.
    """
    if not isinstance(question, str):
        question = str(question)

    text = question.strip()

    text = re.sub(
        r"Describe how you derived the rule and your overall reasoning process in detail "
        r"before you submit your answer\.\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"Your final answer must be placed in \\boxed\{\} and should be just the test output grid itself\.\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = text.replace(
        "Below is a test input grid. Predict the corresponding output grid by applying the rule you found.",
        "Apply the same rule to the test input.",
    )

    text = re.sub(r"Example\s+1:", "Example 1", text)
    text = re.sub(r"Example\s+2:", "Example 2", text)
    text = re.sub(r"Example\s+3:", "Example 3", text)

    text = text.strip()
    text += "\n\nReturn the final output grid in \\boxed{} using space-separated integers only."
    return text


def strip_inlined_assistant_prefix(text: str) -> str:
    """
    Remove inlined assistant transcript like:
    'Assistant: Let me solve this step by step.'
    """
    if not isinstance(text, str):
        text = str(text)

    text = re.sub(
        r"\n?Assistant:\s*Let me solve this step by step\.\s*$",
        "",
        text.strip(),
        flags=re.IGNORECASE,
    )
    return text.strip()


def extract_prompt_content(prompt_field) -> str:
    """
    Extract the user content from a prompt field that may be:
    - a list of dicts
    - a numpy object array
    - a single dict
    """
    if prompt_field is None:
        return ""

    if isinstance(prompt_field, dict):
        return str(prompt_field.get("content", ""))

    if isinstance(prompt_field, list) and len(prompt_field) > 0:
        first = prompt_field[0]
        if isinstance(first, dict):
            return str(first.get("content", ""))

    # Handles numpy arrays / object arrays
    try:
        if len(prompt_field) > 0:
            first = prompt_field[0]
            if isinstance(first, dict):
                return str(first.get("content", ""))
    except Exception:
        pass

    return ""


def parse_countdown_question(question_text: str, reward_model: dict) -> tuple[str, str]:
    """
    Extract numbers and target from question text if possible.
    Fall back to reward_model['ground_truth'].
    Returns:
        numbers_str, target_str
    """
    numbers_str = None
    target_str = None

    if isinstance(question_text, str):
        q = question_text.strip()

        # Try patterns like:
        # "Using the numbers 5, 17, 91 ..."
        m_numbers = re.search(
            r"Using the numbers\s+(.+?)\s+and basic arithmetic operations",
            q,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m_numbers:
            numbers_str = m_numbers.group(1).strip()

        # Try patterns like:
        # "equals 113"
        m_target = re.search(
            r"equals\s+(-?\d+(?:\.\d+)?)",
            q,
            flags=re.IGNORECASE,
        )
        if m_target:
            target_str = m_target.group(1).strip()

    gt = reward_model.get("ground_truth", {}) if isinstance(reward_model, dict) else {}

    if numbers_str is None:
        gt_numbers = gt.get("numbers", "")
        if isinstance(gt_numbers, str):
            numbers_str = gt_numbers
        elif isinstance(gt_numbers, (list, tuple)):
            numbers_str = ", ".join(map(str, gt_numbers))
        else:
            numbers_str = str(gt_numbers)

    if target_str is None:
        target = gt.get("target", "")
        target_str = str(target)

    numbers_str = re.sub(r"[\[\]]", "", str(numbers_str)).strip()
    numbers_str = re.sub(r"\s+", " ", numbers_str)

    return numbers_str, target_str


def build_countdown_user_prompt(numbers_str: str, target_str: str) -> str:
    return (
        "Task: Arithmetic construction\n\n"
        "Using the given numbers and the operations +, -, *, /, construct an "
        "expression that equals the target.\n"
        "Use each number exactly once.\n\n"
        f"Numbers: {numbers_str}\n"
        f"Target: {target_str}\n\n"
        "Return a valid arithmetic expression in \\boxed{}."
    )


def clean_zebra_question(question: str) -> str:
    """
    Clean and standardize zebra puzzle text.
    """
    if not isinstance(question, str):
        question = str(question)

    text = question.strip()

    # Remove verbose final answer instruction
    text = re.sub(
        r"Provide only the name of the person as your final answer.*?\\boxed\{Alice\}\.",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )

    # Normalize question wording
    text = re.sub(
        r"What is Name of the person who lives in House 1\?",
        "Who lives in House 1?",
        text,
        flags=re.IGNORECASE,
    )

    text = text.strip()

    # Add task header + clean ending
    text = "Task: Logic puzzle\n\n" + text + "\n\nReturn only the name in \\boxed{}."

    return text


STYLES = {
    "arc": "exact_match_boxed",
    "countdown": "countdown_boxed_expression",
    "zebra": "exact_match_boxed_case_insensitive",
}


def convert_row(row, task, split, index):
    """Keep the notebook's prompts and ground truth with a consistent schema."""
    reward = row.get("reward_model")
    if not isinstance(reward, dict):
        raise ValueError(f"{task}/{split}/{index}: reward_model must be a mapping")
    truth = reward.get("ground_truth", reward)
    if not isinstance(truth, dict) or truth.get("target") is None:
        raise ValueError(f"{task}/{split}/{index}: missing ground-truth target")
    extra = row.get("extra_info")
    extra = extra if isinstance(extra, dict) else {}
    raw_prompt = strip_inlined_assistant_prefix(extract_prompt_content(row.get("prompt")))
    question = extra.get("question", "")
    source_text = question.strip() if isinstance(question, str) and question.strip() else raw_prompt
    if not source_text:
        raise ValueError(f"{task}/{split}/{index}: missing question and prompt")
    numbers = truth.get("numbers")
    if numbers is not None:
        if isinstance(numbers, str):
            numbers = [int(x.strip()) for x in numbers.split(",") if x.strip()]
        else:
            numbers = [int(x) for x in numbers]
    if task == "arc":
        user = clean_question_text(source_text)
    elif task == "zebra":
        user = clean_zebra_question(source_text)
    elif task == "countdown":
        if not numbers:
            raise ValueError(f"{task}/{split}/{index}: missing countdown numbers")
        # As in the notebook, the question takes precedence over reward metadata.
        numbers_text, target_text = parse_countdown_question(
            question, {"ground_truth": {"target": truth["target"], "numbers": numbers}}
        )
        user = build_countdown_user_prompt(numbers_text, target_text)
    else:
        raise ValueError(f"unknown Reasoning task: {task}")
    return {
        "data_source": f"StructuredReasoning/{task}",
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}],
        "reward_model": {
            "ground_truth": {"target": str(truth["target"]), "numbers": numbers},
            "style": STYLES[task],
        },
        "extra_info": {
            "difficulty": int(extra.get("difficulty", -1)),
            "index": int(extra.get("index", -1)),
            "split": str(extra.get("split", "")),
            "type": str(extra.get("type", "")),
            "question": str(extra.get("question", "")),
            "original_prompt_text": raw_prompt,
        },
    }


# Explicit nested types avoid Arrow's null-only inference on ARC/zebra shards.
SCHEMA = pa.schema(
    [
        ("data_source", pa.string()),
        ("prompt", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
        (
            "reward_model",
            pa.struct(
                [
                    ("ground_truth", pa.struct([("target", pa.string()), ("numbers", pa.list_(pa.int64()))])),
                    ("style", pa.string()),
                ]
            ),
        ),
        (
            "extra_info",
            pa.struct(
                [("difficulty", pa.int64()), ("index", pa.int64())]
                + [(key, pa.string()) for key in ("split", "type", "question", "original_prompt_text")]
            ),
        ),
    ]
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_source(input_dir, name):
    if input_dir is not None:
        path = input_dir / name
        return pd.read_parquet(path), sha256(path)

    print(f"Downloading {name} from ServiceNow/sec at {SEC_REVISION}", flush=True)
    with urllib.request.urlopen(f"{SEC_URL}/{name}", timeout=60) as response:
        content = response.read()
    digest = hashlib.sha256(content).hexdigest()
    if digest != SEC_SHA256[name]:
        raise ValueError(f"SHA-256 mismatch for {name}: expected {SEC_SHA256[name]}, got {digest}")
    return pd.read_parquet(BytesIO(content)), digest


def prepare(input_dir, output_dir, *, tasks=("arc", "countdown", "zebra"), train_size=30000, seed=42):
    """Preserve input splits; sample training only, and record input/output hashes."""
    if input_dir is not None:
        input_dir = Path(input_dir).expanduser()
    output_dir = Path(output_dir).expanduser()
    if not tasks or len(set(tasks)) != len(tasks) or any(task not in STYLES for task in tasks):
        raise ValueError("tasks must be distinct Reasoning task names")
    if type(train_size) is not int or train_size < 0:
        raise ValueError("train_size must be nonnegative (0 keeps all rows)")
    destinations = [output_dir / name for name in ("train.parquet", "test.parquet", "manifest.json")]
    if any(path.exists() for path in destinations):
        raise FileExistsError("output already exists; use a fresh output directory")
    manifest = dict(version=1, tasks=list(tasks), seed=seed, train_size=train_size, inputs={}, outputs={})
    if input_dir is None:
        manifest["source_url"] = SEC_URL
    converted = {}
    for split in ("train", "test"):
        rows = []
        for task in tasks:
            name = f"{split}_{task}.parquet"
            frame, digest = read_source(input_dir, name)
            if frame.empty:
                raise ValueError(f"empty input: {name}")
            manifest["inputs"][name] = dict(rows=len(frame), sha256=digest)
            rows.extend(convert_row(row, task, split, i) for i, row in enumerate(frame.to_dict("records")))
        if split == "train" and train_size:
            if train_size > len(rows):
                raise ValueError(f"requested {train_size} training rows, but only {len(rows)} available")
            indices = pd.Series(range(len(rows))).sample(n=train_size, random_state=seed).tolist()
            rows = [rows[i] for i in indices]
            if {f"StructuredReasoning/{task}" for task in tasks} != {row["data_source"] for row in rows}:
                raise ValueError("training sample lost a source; increase --train-size")
        converted[split] = pa.Table.from_pylist(rows, schema=SCHEMA)
        manifest["outputs"][f"{split}.parquet"] = dict(
            rows=len(rows), sources=dict(Counter(row["data_source"] for row in rows))
        )
    # Validate both splits before writing either one. Never mix train/test rows.
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, table in converted.items():
        path = output_dir / f"{split}.parquet"
        pq.write_table(table, path)
        manifest["outputs"][path.name]["sha256"] = sha256(path)
    destinations[-1].write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Use local SEC Parquet files instead of downloading them")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Separate destination; existing outputs are rejected"
    )
    parser.add_argument("--tasks", nargs="+", choices=tuple(STYLES), default=list(STYLES))
    parser.add_argument("--train-size", type=int, default=30000, help="Training subset size; 0 retains all rows")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = prepare(args.input_dir, args.output_dir, tasks=args.tasks, train_size=args.train_size, seed=args.seed)
    print(json.dumps(manifest["outputs"], indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
