"""Example stateless tool for the text-only math agent."""

from verl.tools.function_tool import function_tool


@function_tool
def multiply(a: int, b: int) -> str:
    """Multiply two integers exactly.

    Args:
        a: First integer.
        b: Second integer.
    """
    if type(a) is not int or type(b) is not int:
        raise ValueError("Expected two integers")
    return str(a * b)
