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

"""Reasoning entry point for data preparation and sequential sampler/model runs.

Default mode is plan: print commands without processing data, importing the GPU
backend, downloading models, or starting Ray. Use an installed v0.10 backend
Python environment for train/all, and pandas/PyArrow for prepare/all.
"""

import argparse
import hashlib
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).absolute().parents[2]


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--mode", choices=("plan", "prepare", "train", "all"), default="plan")
    result.add_argument("--input-dir", type=Path, help="Use local SEC Parquet files instead of downloading them")
    result.add_argument("--data-dir", type=Path, required=True, help="Prepared train/test parquet directory")
    result.add_argument("--output-dir", type=Path, default=Path("checkpoints/ducb_reasoning"))
    result.add_argument(
        "--tasks", nargs="+", choices=("arc", "countdown", "zebra"), default=["arc", "countdown", "zebra"]
    )
    result.add_argument(
        "--train-size", type=int, default=30000, help="Preparation subset size; 0 keeps all training rows"
    )
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-1.5B-Instruct"])
    result.add_argument("--samplers", nargs="+", choices=("uniform", "ducb"), default=["uniform", "ducb"])
    result.add_argument("--nnodes", type=positive_int, default=1, help="Number of training nodes")
    result.add_argument("--ngpus", type=positive_int, default=2, help="GPUs per node")
    result.add_argument("--tp-size", type=positive_int, default=2, help="Rollout tensor-parallel size")
    result.add_argument("--beta", type=float, default=0.975, help="DUCB decay (default 0.975)")
    result.add_argument("--eps", type=float, default=0.075, help="DUCB confidence coefficient (default 0.075)")
    result.add_argument(
        "--prompt-budget", type=positive_int, help="Override the recipe's training prompt budget per sampler"
    )
    result.add_argument(
        "--skip-initial-validation",
        action="store_true",
        help="Skip a duplicate step-0 evaluation; retain periodic and final validation",
    )
    result.add_argument("--batch-size", type=positive_int, default=64, help="Fresh prompts per trainer step")
    result.add_argument("--mini-batch-size", type=positive_int, default=16)
    result.add_argument("--micro-batch-size", type=positive_int, default=4, help="Sequences per GPU")
    result.add_argument("--rollouts", type=positive_int, default=5)
    result.add_argument(
        "--resume", action="store_true", help="Use each run's latest checkpoint instead of starting fresh"
    )
    return result


def validate(args):
    """Check plan consistency without importing any training services."""
    if args.train_size < 0 or args.seed < 0:
        raise ValueError("train-size and seed must be nonnegative")
    for name in ("models", "samplers", "tasks"):
        values = getattr(args, name)
        if len(set(values)) != len(values):
            raise ValueError(f"duplicate {name} would reuse the same output")
    if args.ngpus % args.tp_size:
        raise ValueError("ngpus must be divisible by tp-size")
    if args.prompt_budget is not None and args.prompt_budget < args.batch_size:
        raise ValueError("prompt-budget must cover at least one full training batch")
    if args.batch_size % args.mini_batch_size:
        raise ValueError("batch-size must be divisible by mini-batch-size")
    if args.mini_batch_size % (args.nnodes * args.ngpus * args.micro_batch_size):
        raise ValueError("mini-batch-size must be divisible by nnodes * ngpus * micro-batch-size")
    if not 0 <= args.beta < 1:
        raise ValueError("beta must be in [0, 1)")
    if not math.isfinite(args.eps) or args.eps <= 0:
        raise ValueError("eps must be positive and finite")
    if args.rollouts < 2:
        raise ValueError("GRPO requires at least two rollouts per prompt")
    args.data_dir = args.data_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.input_dir is not None:
        args.input_dir = args.input_dir.expanduser().resolve()


def override(key, value):
    """Quote strings for Hydra's override grammar, independently of shell quoting."""
    return f"{key}={json.dumps(value)}"


def preparation_command(args):
    """Use the same processor for both samplers, with an explicit split and seed."""
    command = [
        sys.executable,
        "-m",
        "recipe.ducb.data.prepare_reasoning",
        "--output-dir",
        str(args.data_dir),
        "--train-size",
        str(args.train_size),
        "--seed",
        str(args.seed),
        "--tasks",
        *args.tasks,
    ]
    if args.input_dir is not None:
        command.extend(["--input-dir", str(args.input_dir)])
    return command


def training_runs(args):
    """Build independent runs; execute them sequentially to avoid GPU contention."""
    runs = []
    for model in args.models:
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model).strip("._-")[:80] or "model"
        digest = hashlib.sha256(model.encode()).hexdigest()[:8]
        for sampler in args.samplers:
            name = f"reasoning_{slug}_{digest}_{sampler}_seed{args.seed}"
            directory = args.output_dir / name
            settings = {
                "data.train_files": str(args.data_dir / "train.parquet"),
                "data.val_files": str(args.data_dir / "test.parquet"),
                "data.seed": args.seed,
                "data.train_batch_size": args.batch_size,
                "data.custom_dataloader.sampler": sampler,
                "actor_rollout_ref.model.path": model,
                "actor_rollout_ref.actor.ppo_mini_batch_size": args.mini_batch_size,
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu": args.micro_batch_size,
                "actor_rollout_ref.rollout.n": args.rollouts,
                "actor_rollout_ref.rollout.tensor_model_parallel_size": args.tp_size,
                "reward.custom_reward_function.path": str(ROOT / "recipe/ducb/core/reward_reasoning.py"),
                "trainer.nnodes": args.nnodes,
                "trainer.n_gpus_per_node": args.ngpus,
                "trainer.val_before_train": not args.skip_initial_validation,
                "trainer.experiment_name": name,
                "trainer.default_local_dir": str(directory),
                "trainer.resume_mode": "auto" if args.resume else "disable",
                "hydra.run.dir": str(directory / "hydra"),
                "hydra.job.chdir": False,
            }
            if args.prompt_budget is not None:
                settings["data.custom_dataloader.prompt_budget"] = args.prompt_budget
            if sampler == "ducb":
                settings["data.custom_dataloader.beta"] = args.beta
                settings["data.custom_dataloader.eps"] = args.eps
            command = [sys.executable, "-m", "recipe.ducb.main", "--config-name", "ducb", "experiment=reasoning"]
            command.extend(override(key, value) for key, value in settings.items())
            runs.append(dict(name=name, directory=directory, command=command))
    return runs


def main(argv=None):
    args_parser = parser()
    args = args_parser.parse_args(argv)
    try:
        validate(args)
    except ValueError as error:
        args_parser.error(str(error))
    preparation = preparation_command(args)
    runs = training_runs(args)
    print(f"Working directory: {ROOT}", flush=True)
    if args.mode == "plan":
        print("Prepare (only with --mode prepare or all):", shlex.join(preparation), flush=True)
        for run in runs:
            print(f"Train {run['name']} (only with --mode train or all):", shlex.join(run["command"]), flush=True)
        return
    if args.mode in ("train", "all"):
        # Preflight every destination before starting any processing or training.
        for run in runs:
            if run["directory"].exists() and any(run["directory"].iterdir()) and not args.resume:
                raise FileExistsError(f"run directory is not empty: {run['directory']}; choose another output-dir")
    if args.mode in ("prepare", "all"):
        subprocess.run(preparation, cwd=ROOT, check=True)
    if args.mode in ("train", "all"):
        for split in ("train", "test"):
            path = args.data_dir / f"{split}.parquet"
            if not path.is_file():
                raise FileNotFoundError(f"missing {path}; use --mode prepare first")
        for run in runs:
            run["directory"].mkdir(parents=True, exist_ok=True)
            logfile = run["directory"] / "console.log"
            print(f"Starting {run['name']}; output: {logfile}", flush=True)
            with logfile.open("a" if args.resume else "w") as stream:
                subprocess.run(run["command"], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
