"""contract.py - the single definition of what a ticket extraction must look like.

This one dictionary is used twice: to write the prompt and to check the reply.
"""
import json

CONTRACT = {
    "reasoning": {"type": "string", "nullable": False, "note": "one sentence"},
    "customer_name": {"type": "string", "nullable": True},
    "product": {"type": "string", "nullable": True},
    "issue_type": {"type": "string", "nullable": False,
                   "allowed": ["billing", "technical", "cancellation", "other"]},
    "urgency": {"type": "string", "nullable": False,
                "allowed": ["urgent", "normal", "low"]},
    "refund_requested": {"type": "boolean", "nullable": False},
    "amount_inr": {"type": "number", "nullable": True},
}

INSTRUCTION = "Write only valid JSON following this contract"


def clean_for_prompt(text):
    """Remove shouting marks and collapse extra spaces."""
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    """Instruction, the contract, optional feedback, and MESSAGE: <text> as the last line."""
    lines = [INSTRUCTION + ":", json.dumps(CONTRACT)]
    if feedback:
        lines.append(feedback)                    # always BEFORE the MESSAGE line
    lines.append("MESSAGE: " + text)
    return "\n".join(lines)


def parse(raw):
    """Strict json.loads. No repairing: a code-fenced reply is a parse failure."""
    try:
        value = json.loads(raw)
    except (ValueError, TypeError) as err:
        raise ValueError("the reply is not valid JSON (%s)" % err)
    if not isinstance(value, dict):
        raise ValueError("the reply is not a JSON object")
    return value


def _type_ok(value, kind):
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "number":                          # a boolean is not a number
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def check(result):
    """Return a list of problems: missing keys, wrong types, values outside the allowed lists."""
    problems = []
    for key, rule in CONTRACT.items():
        if key not in result:
            problems.append("missing key %s" % key)
            continue
        value = result[key]
        if value is None:
            if not rule.get("nullable", False):
                problems.append("%s must not be null" % key)
            continue
        if not _type_ok(value, rule["type"]):
            problems.append("%s must be a %s" % (key, rule["type"]))
            continue
        if "allowed" in rule and value not in rule["allowed"]:
            problems.append("%s must be one of %s" % (key, ", ".join(rule["allowed"])))
    return problems