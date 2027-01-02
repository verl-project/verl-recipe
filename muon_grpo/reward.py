"""GSM8K scoring for this study: the last number in the answer has to equal the ground truth.

verl's default for ``openai/gsm8k`` only accepts ``#### 42``. Qwen2.5-0.5B-Instruct mostly writes
``\\boxed{42}`` or bold numbers instead, so correct answers score 0 (1 of 1319 at step 0 on the test split)
and GRPO has almost nothing to learn from.
"""

import re

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    numbers = _NUMBER.findall(solution_str[-300:])
    if not numbers:
        return 0.0
    # commas are digit grouping; "72." and "72.00" both mean 72
    return float(float(numbers[-1].replace(",", "")) == float(ground_truth.replace(",", "")))
