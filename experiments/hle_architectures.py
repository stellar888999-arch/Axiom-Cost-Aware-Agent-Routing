"""Execute the shared role configurations on closed-book text questions."""

from hashlib import sha256
import json
from time import monotonic

from experiments.agent_architectures import CONFIGURATIONS, parse_review
from src.model_adapter.base import ModelMessage


FLASH = "deepseek-flash"
PRO = "gpt-6.1-sol"
FINAL = "End with 'Final answer:' followed by your answer, or the option letter for multiple choice."
PROMPTS = {
    "planner": "Outline the steps and checks needed to solve the question. Do not give the solution or final answer.",
    "single": f"Solve the question independently. {FINAL}",
    "research": "Analyze the problem and suggest solution methods, assumptions, and checks for the solver.",
    "coding": f"Solve the question using the plan and any research handoff. {FINAL}",
    "reviewer": "Check the proposed answer independently. Return a JSON object with one string field "
                "named correction. Use an empty string if correct, otherwise give one actionable correction.",
    "correction": f"Revise your answer using the review feedback. {FINAL}",
    "unassisted_retry": f"Check the proposed answer independently and revise it if needed. {FINAL}",
}


def save_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sample(role, model, adapters, context, max_tokens):
    start = monotonic()
    messages = [ModelMessage("system", PROMPTS[role]),
                ModelMessage("user", json.dumps(context, ensure_ascii=False))]
    response = adapters[model]().chat(messages, max_tokens=max_tokens)
    return {
        "role": role, "model": model, "reported_model": response.model,
        "reported_effort": response.reasoning_effort, "answer": response.content,
        "stop": response.finish_reason, "usage": response.usage,
        "seconds": round(monotonic() - start, 3),
    }


def run_question(item, index, configs, adapters, output, max_tokens):
    paths = {config: output / f"{index:02d}-{config}.json" for config in configs}
    pending = {}
    for config, path in paths.items():
        if path.is_file():
            prior = json.loads(path.read_text(encoding="utf-8"))
            if (prior["id"], prior["max_output_tokens"]) != (item["id"], max_tokens):
                raise ValueError(f"Existing record has a different question or budget: {path}")
            if "error" not in prior:
                continue
        pending[config] = path
    if not pending:
        return True

    context = {"question": item["question"]}
    plan_path = output / f"{index:02d}.plan.json"
    if plan_path.is_file():
        cached = json.loads(plan_path.read_text(encoding="utf-8"))
        if (cached["id"], cached["max_output_tokens"]) != (item["id"], max_tokens):
            raise ValueError(f"Cached plan does not match the question or budget: {plan_path}")
        plan = cached["call"]
    else:
        plan = sample("planner", PRO, adapters, context, max_tokens)
        if not plan["answer"].strip() or plan["stop"] == "length":
            raise RuntimeError(f"HLE planner did not produce a complete plan for question {index}.")
        save_json(plan_path, {"id": item["id"], "max_output_tokens": max_tokens, "call": plan})
    plan_hash = sha256(plan["answer"].encode("utf-8")).hexdigest()

    success = True
    for config, path in pending.items():
        elapsed = monotonic()
        state = {**context, "shared_plan": plan["answer"]}
        record = {"id": item["id"], "configuration": config, "plan_sha256": plan_hash,
                  "plan_file": plan_path.name, "max_output_tokens": max_tokens, "stages": []}

        def stage(role):
            model = PRO if role == "reviewer" or config == "R0" else FLASH
            result = sample(role, model, adapters, state, max_tokens)
            record["stages"].append(result)
            return result

        try:
            draft = None
            for role in CONFIGURATIONS[config]:
                result = stage(role)
                if role == "research":
                    state["research_handoff"] = result["answer"]
                elif role == "reviewer":
                    try:
                        feedback = parse_review(result["answer"])
                    except ValueError:
                        record["review_status"] = "invalid_or_missing_verdict"
                    else:
                        record["review_status"] = "correction_requested" if feedback else "no_correction"
                        if feedback:
                            state["reviewer_correction"] = feedback
                            revision = stage("correction")
                            if revision["answer"].strip():
                                draft = revision
                else:
                    draft = result
                    state["draft_answer"] = draft["answer"]
            record.update(answer=draft["answer"], stop=draft["stop"], final_role=draft["role"])
        except (OSError, RuntimeError, ValueError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            success = False
        record["seconds"] = round(monotonic() - elapsed, 3)
        save_json(path, record)
        print(path.stem, record.get("stop", "error"), flush=True)
    return success
