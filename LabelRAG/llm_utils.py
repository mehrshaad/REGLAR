from .dependencies import tiktoken


def get_token_count(text: str | int, model: str = "gpt-4o-mini") -> int:
    """
    Returns approximate token count for a text.
    Falls back to cl100k_base if model encoding is unknown.
    """
    if not text:
        return 0

    try:
        encoding = tiktoken.encoding_for_model(model)

    except Exception:
        encoding = tiktoken.get_encoding("cl100k_base")

    return len(encoding.encode(text))


def calculate_llm_cost(pricing: dict, input_tokens: int,
                       output_tokens: int) -> dict:
    input_cost = (input_tokens * pricing["input_per_token"])

    output_cost = (output_tokens * pricing["output_per_token"])

    total_cost = input_cost + output_cost

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost
    }
