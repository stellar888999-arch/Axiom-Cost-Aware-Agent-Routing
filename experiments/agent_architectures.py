"""Role sequences and review verdicts shared across benchmark runners."""

import json


CONFIGURATIONS = {
    "C0": ("single",),
    "C1": ("research", "coding"),
    "C2": ("coding", "reviewer"),
    "C3": ("research", "coding", "reviewer"),
    "R0": ("single",),
}


def parse_review(output):
    decoder = json.JSONDecoder()
    for index, char in enumerate(output):
        if char != "{":
            continue
        try:
            verdict, _ = decoder.raw_decode(output, index)
        except json.JSONDecodeError:
            continue
        if isinstance(verdict, dict) and isinstance(verdict.get("correction"), str):
            return verdict["correction"].strip()
    raise ValueError("Reviewer did not return a JSON object with a correction string")
