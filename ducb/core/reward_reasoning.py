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

"""Reasoning rule scorer ported from the original experiment, without metric changes."""

import ast
import operator as op
import random
import re
from collections import Counter
from typing import Any, Iterable, Optional

_DEBUG_ENABLED = False
_DEBUG_SAMPLE_RATE = 64


def _debug_enabled() -> bool:
    return _DEBUG_ENABLED and random.randint(1, _DEBUG_SAMPLE_RATE) == 1


def remove_boxed(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    left = "\\boxed{"
    if s.startswith(left) and s.endswith("}"):
        return s[len(left) : -1]
    return None


def last_boxed_only_string(string: Optional[str]) -> Optional[str]:
    if not string:
        return None

    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        elif string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        return None
    return string[idx : right_brace_idx + 1]


def _normalize_whitespace(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    return " ".join(str(text).strip().split())


def extract_solution(solution_str: Optional[str]) -> Optional[str]:
    """Extract the final boxed answer from a model response.

    This is intentionally tolerant:
    - works whether or not the text contains "Assistant:" / chat markers
    - uses the last boxed/fboxed span anywhere in the response
    - falls back to a plain final line if no box exists
    """
    if not solution_str:
        return None

    text = str(solution_str)

    # Keep only the assistant portion if a marker exists.
    if "Assistant:" in text:
        text = text.split("Assistant:", 1)[1]
    elif "<|im_start|>assistant" in text:
        text = text.split("<|im_start|>assistant", 1)[1]

    boxed = last_boxed_only_string(text)
    if boxed is not None:
        return _normalize_whitespace(remove_boxed(boxed))

    # Fallback: use the last non-empty line.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None
    return _normalize_whitespace(lines[-1])


def _extract_ground_truth_field(ground_truth: dict[str, Any], key: str, default: Any = None) -> Any:
    if key in ground_truth:
        return ground_truth.get(key, default)
    nested = ground_truth.get("ground_truth")
    if isinstance(nested, dict):
        return nested.get(key, default)
    return default


def _extract_data_source(payload: dict[str, Any]) -> Optional[str]:
    data_source = payload.get("data_source")
    if data_source:
        ds = str(data_source).lower()
        # tolerate names like zebra-easy-train
        if ds.startswith("zebra"):
            return "zebra"
        return ds

    payload_type = payload.get("type")
    if payload_type:
        ds = str(payload_type).lower()
        if ds.startswith("zebra"):
            return "zebra"
        return ds

    return None


def _normalize_text_answer(answer: Optional[str]) -> Optional[str]:
    if answer is None:
        return None
    answer = _normalize_whitespace(answer)
    if answer is None:
        return None
    return answer.strip().lower()


def _score_exact_text(solution_str: str, ground_truth: dict[str, Any], format_score: float, score: float) -> float:
    target = _extract_ground_truth_field(ground_truth, "target")
    extracted = extract_solution(solution_str)
    do_print = _debug_enabled()

    if do_print:
        print("--------------------------------")
        print(f"Target: {target}")
        print(f"Extracted answer: {extracted}")
        print(f"Solution string: {solution_str}")

    if extracted is None:
        if do_print:
            print("No answer found")
        return 0.0

    if _normalize_text_answer(extracted) == _normalize_text_answer(target):
        if do_print:
            print("Correct answer")
        return score

    if do_print:
        print("Wrong answer")
    return format_score


_ALLOWED_BINOPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
}

_ALLOWED_UNARYOPS = {
    ast.UAdd: lambda x: x,
    ast.USub: lambda x: -x,
}


def _safe_eval_expr(expr: str) -> Optional[float]:
    """Safely evaluate arithmetic with +, -, *, / and parentheses only."""
    try:
        parsed = ast.parse(expr, mode="eval")
    except Exception:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return float(node.value)
            raise ValueError("Invalid constant")
        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_BINOPS:
                raise ValueError("Operator not allowed")
            return _ALLOWED_BINOPS[op_type](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_UNARYOPS:
                raise ValueError("Unary operator not allowed")
            return _ALLOWED_UNARYOPS[op_type](_eval(node.operand))
        raise ValueError("Invalid expression")

    try:
        return _eval(parsed)
    except Exception:
        return None


def _parse_numbers(numbers: Any) -> Optional[list[int]]:
    if numbers is None:
        return None
    if isinstance(numbers, str):
        numbers = [x.strip() for x in numbers.split(",") if x.strip()]
    try:
        return [int(x) for x in numbers]
    except Exception:
        return None


def validate_equation(equation_str: str, available_numbers: Iterable[int]) -> bool:
    """Validate that the expression uses exactly the provided integers once each."""
    try:
        numbers_in_eq = [int(n) for n in re.findall(r"\d+", equation_str)]
        return Counter(numbers_in_eq) == Counter(int(x) for x in available_numbers)
    except Exception:
        return False


def _score_countdown(solution_str: str, ground_truth: dict[str, Any], format_score: float, score: float) -> float:
    target_raw = _extract_ground_truth_field(ground_truth, "target")
    numbers_raw = _extract_ground_truth_field(ground_truth, "numbers")
    numbers = _parse_numbers(numbers_raw)

    try:
        target = float(target_raw)
    except Exception:
        target = None

    equation = extract_solution(solution_str)
    do_print = _debug_enabled()

    if do_print:
        print("--------------------------------")
        print(f"Target: {target} | Numbers: {numbers}")
        print(f"Extracted equation: {equation}")
        print(f"Solution string: {solution_str}")

    if equation is None:
        if do_print:
            print("No equation found")
        return 0.0

    if target is None or numbers is None:
        if do_print:
            print("Missing or malformed ground truth")
        return 0.0

    if not validate_equation(equation, numbers):
        if do_print:
            print("Invalid equation: wrong numbers used")
        return format_score

    result = _safe_eval_expr(equation)
    if result is None:
        if do_print:
            print("Could not evaluate equation")
        return format_score

    if abs(result - target) < 1e-5:
        if do_print:
            print(f"Correct equation: {equation} = {result}")
        return score

    if do_print:
        print(f"Wrong result: equation = {result}, target = {target}")
    return format_score


def compute_score_arc(
    solution_str: str,
    ground_truth: dict[str, Any],
    method: str = "strict",
    format_score: float = 0.1,
    score: float = 1.0,
) -> float:
    del method
    return _score_exact_text(solution_str, ground_truth, format_score, score)


def compute_score_countdown(
    solution_str: str,
    ground_truth: dict[str, Any],
    method: str = "strict",
    format_score: float = 0.1,
    score: float = 1.0,
) -> float:
    del method
    return _score_countdown(solution_str, ground_truth, format_score, score)


def compute_score_zebra(
    solution_str: str,
    ground_truth: dict[str, Any],
    method: str = "strict",
    format_score: float = 0.1,
    score: float = 1.0,
) -> float:
    del method
    return _score_exact_text(solution_str, ground_truth, format_score, score)


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: dict[str, Any],
    extra_info: dict[str, Any],
    method: str = "strict",
    format_score: float = 0.1,
    score: float = 1.0,
) -> float:
    if data_source.endswith("arc"):
        return compute_score_arc(solution_str, ground_truth, method, format_score, score)
    if data_source.endswith("countdown"):
        return compute_score_countdown(solution_str, ground_truth, method, format_score, score)
    if data_source.endswith("zebra"):
        return compute_score_zebra(solution_str, ground_truth, method, format_score, score)

    print(f"Unknown data source: {ground_truth.get('data_source')}")
    return 0.0
