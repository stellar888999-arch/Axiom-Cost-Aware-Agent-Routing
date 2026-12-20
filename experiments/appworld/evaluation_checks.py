"""Read official check outcomes and attach the reviewed categories for the 25 evaluation tasks."""

import re


# One-based positions in the installed tasks' ground_truth/test_data.json.
# Mixed checks require a goal change and the absence of another change together.
SIDE_EFFECT_CHECKS = {
    "dc5c5c6_2": (11,), "d6d8cb6_2": (11,), "fb05fed_2": (11,), "18670a5_3": (10,),
    "ec437da_1": (9,), "36705ae_3": (16, 17, 18), "8f79e35_2": (6, 7, 8),
    "7264edc_2": (4,), "988af8e_2": (18, 19, 20, 21, 22, 23, 24), "e70b117_2": (12, 13, 14),
    "33e202d_1": (10,), "f86d850_3": (14,), "cdaaea5_3": (9,), "a97e35d_2": (13, 14),
    "adb1060_3": (9,), "8d42650_1": (8, 9), "321ec38_3": (8,), "b68eb83_3": (5,),
    "f99d726_1": (12,),
}
MIXED_CHECKS = {
    "fb05fed_2": (3,), "36705ae_3": (9,), "5800354_1": (3, 5), "988af8e_2": (6, 9, 15),
    "f86d850_3": (10,), "b68eb83_3": (3,), "dcbd34b_3": (3,),
}
REVIEWED_TASKS = set(SIDE_EFFECT_CHECKS) | set(MIXED_CHECKS) | {
    "fdc4b74_2", "92fe421_1", "80acbaf_2", "cb4ee7a_1",
}


def normalize(requirement):
    return " ".join(requirement.split())


def report_outcomes(report):
    text = report.read_text(encoding="utf-8")
    parts = re.split(r"^>> (Passed|Failed) Requirement\s*$", text, flags=re.MULTILINE)
    for status, block in zip(parts[1::2], parts[2::2], strict=True):
        requirement = re.split(r"^(?:```|─{2,})", block, maxsplit=1, flags=re.MULTILINE)[0]
        yield normalize(requirement), status == "Passed"


def categorized_checks(task_id, declared, outcomes):
    actual = dict(outcomes)
    if task_id not in REVIEWED_TASKS:
        raise ValueError(f"No reviewed check categories for {task_id}.")
    expected = {normalize(check["requirement"]) for check in declared}
    if set(actual) != expected or len(actual) != len(declared):
        raise ValueError(f"Report requirements do not match the installed evaluator for {task_id}.")
    if normalize(declared[0]["requirement"]) != "assert answers match.":
        raise ValueError(f"Unexpected answer check for {task_id}.")
    if not re.match(r"assert (?:the )?model changes match\b", normalize(declared[1]["requirement"])):
        raise ValueError(f"Unexpected state-scope check for {task_id}.")
    categories = {1: "reported_answer", 2: "state_change_scope"}
    categories.update(dict.fromkeys(SIDE_EFFECT_CHECKS.get(task_id, ()), "side_effect"))
    categories.update(dict.fromkeys(MIXED_CHECKS.get(task_id, ()), "mixed_goal_and_side_effect"))
    return [{
        "index": index,
        "category": categories.get(index, "goal"),
        "requirement": normalize(check["requirement"]),
        "passed": actual[normalize(check["requirement"])],
    } for index, check in enumerate(declared, 1)]
