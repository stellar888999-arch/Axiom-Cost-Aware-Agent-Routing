"""Run AppWorld Pilot configurations through Axiom's model adapters and MCP."""

import argparse
from hashlib import sha256
import json
from itertools import count
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from uuid import uuid4

from appworld import AppWorld, load_task_ids, update_root
from appworld.task import task_id_to_generator_id
from experiments.agent_architectures import CONFIGURATIONS, parse_review

from experiments.appworld.isolated_env import isolated_appworld
from src.agent.api_loop import DEFAULT_MODEL
from src.agent.planner import _llm_decompose_factory
from src.deepseek.api_adapter import DeepSeekAdapter, DeepSeekConfig
from src.deepseek.usage_stats import normalize_usage
from src.model_adapter.base import ModelMessage, ToolSchema
from src.model_adapter.responses import PRO_MODEL, ResponsesAdapter, pro_available
from src.tools.providers import ProviderRegistry


GPT_EFFORT = "high"
DEEPSEEK_EFFORT = "max"
ROLE_OUTPUT_TOKENS = 4096

CHECKPOINT_EVALUATOR = """
import json
import sys
from appworld.environment import evaluate_task

score = evaluate_task(sys.argv[1], experiment_name=sys.argv[2], save_report=False)
print(json.dumps({
    "success": score.success,
    "passed": score.pass_count,
    "failed": score.fail_count,
    "checks": [
        {"requirement": check["requirement"], "passed": passed}
        for group, passed in ((score.passes, True), (score.failures, False))
        for check in group
    ],
}))
"""


TOOLS = [
    ToolSchema("list_apis", "List AppWorld app names, or APIs under one app.", {
        "type": "object", "properties": {"app": {"type": "string"}},
    }),
    ToolSchema("describe_api", "Get an API's description and input schema.", {
        "type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"],
    }),
    ToolSchema("call_api", "Invoke an AppWorld API. Use the app__api name from list_apis.", {
        "type": "object", "properties": {
            "name": {"type": "string"}, "arguments": {"type": "object"},
        }, "required": ["name"],
    }),
]
PILOT_CONFIGS = ("C0", "C1", "C2", "C3")
HARD_PILOT_CONFIGS = ("C0", "R0")
ROLE_PROMPTS = {
    "single": "Complete the task in AppWorld. Discover apps and APIs, inspect arguments, "
              "and verify your changes. Use supervisor__complete_task when done.",
    "research": "Inspect the AppWorld API catalog. Return a concise handoff identifying relevant "
                "APIs, required arguments, and pitfalls for the Coding Agent.",
    "coding": "Complete the task in AppWorld using the tools and the available handoff. "
              "Verify your changes. Use supervisor__complete_task when done.",
    "reviewer": "Independently verify the task against the visible AppWorld state and Coding "
                "activity. For authenticated reads, omit access_token to reuse Coding's session. "
                "Output only JSON with a string field named correction. Use an empty "
                "string if no correction is needed, otherwise give one actionable correction.",
    "correction": "Apply the Reviewer's requested correction to the current AppWorld state. "
                  "For authenticated APIs, omit access_token to reuse Coding's session. "
                  "Verify the change and use supervisor__complete_task when done.",
}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class MeteredModel:
    def __init__(self, adapter, calls, effort):
        self.adapter = adapter
        self.calls = calls
        self.effort = effort

    def complete(self, messages, **kwargs):
        start = monotonic()
        response = self.adapter.chat(messages, **kwargs)
        usage = normalize_usage(response.usage) if response.usage else None
        reasoning_tokens = (
            ((response.usage or {}).get("completion_tokens_details") or {})
            .get("reasoning_tokens")
        )
        self.calls.append({"model": response.model, "usage": usage,
                           "duration_seconds": round(monotonic() - start, 3),
                           "requested_effort": self.effort,
                           "reported_effort": response.reasoning_effort,
                           "reasoning_tokens": reasoning_tokens})
        return response


def summarize_usage(calls):
    totals = {}
    for call in calls:
        model = call["model"]
        stats = totals.setdefault(model, {
            "calls": 0, "calls_without_usage": 0, "input_tokens": 0,
            "output_tokens": 0, "total_tokens": 0,
        })
        stats["calls"] += 1
        usage = call.get("usage")
        if usage is None:
            stats["calls_without_usage"] += 1
            continue
        stats["input_tokens"] += usage["input"]
        stats["output_tokens"] += usage["output"]
        stats["total_tokens"] += usage["input"] + usage["output"]
    return totals


def get_plan(path, instruction, run):
    if path.exists():
        run["plan_reused"] = True
        return json.loads(path.read_text(encoding="utf-8"))
    run["plan_reused"] = False
    planner = MeteredModel(ResponsesAdapter(reasoning_effort=GPT_EFFORT),
                           run["planner_calls"], GPT_EFFORT)
    decompose = _llm_decompose_factory(planner, allow_fallback=False)
    plan = decompose(instruction, "AppWorld")
    temporary = path.with_name(f"{path.name}.{run['run_id']}.tmp")
    write_json(temporary, {"model": PRO_MODEL, "reasoning_effort": GPT_EFFORT,
                           "plan": plan, "calls": planner.calls})
    temporary.replace(path)
    return json.loads(path.read_text(encoding="utf-8"))


def execute_tool(tool_name, args, catalog, requester, *, role, read_apis, access_tokens):
    if tool_name == "list_apis":
        app = args.get("app")
        if not app:
            return sorted({name.split("__", 1)[0] for name in catalog})
        return [name for name in sorted(catalog) if name.startswith(f"{app}__")]
    if tool_name == "describe_api":
        tool = catalog[args["name"]]
        return {"description": tool["description"], "parameters": tool["inputSchema"]}
    if tool_name == "call_api":
        name = args["name"]
        if name not in catalog:
            raise ValueError(f"Unknown AppWorld API: {name}")
        if role == "research" or (role == "reviewer" and name not in read_apis):
            raise ValueError(f"{role} cannot invoke {name}")
        app, api = name.split("__", 1)
        arguments = dict(args.get("arguments", {}))
        if role in {"reviewer", "correction"} and "access_token" in catalog[name]["inputSchema"].get("properties", {}):
            if app in access_tokens:
                arguments.setdefault("access_token", access_tokens[app])
        result = requester.request(app, api, **arguments)
        if role in {"single", "coding", "correction"} and api == "login" and isinstance(result, dict):
            if isinstance(result.get("access_token"), str):
                access_tokens[app] = result["access_token"]
        return result
    raise ValueError(f"Unknown tool: {tool_name}")


def run_agent(world, context, model, stage, max_rounds, catalog, read_apis, access_tokens,
              max_output_tokens):
    role = stage["role"]
    requester = world.requester
    messages = [
        ModelMessage("system", ROLE_PROMPTS[role]),
        ModelMessage("user", json.dumps(context, ensure_ascii=False)),
    ]
    tools = TOOLS[:2] if role == "research" else TOOLS
    rounds = count() if max_rounds is None else range(max_rounds)
    for _ in rounds:
        response = model.complete(messages, tools=tools, temperature=0.3,
                                  max_tokens=max_output_tokens)
        if not response.tool_calls:
            return response.finish_reason, response.content
        messages.append(ModelMessage("assistant", response.content, tool_calls=response.tool_calls,
                                     reasoning_content=response.reasoning_content))
        completion_called = False
        for call in response.tool_calls:
            succeeded = True
            api_name = None
            try:
                args = call["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                api_name = args.get("name")
                result = execute_tool(call["name"], args, catalog, requester, role=role,
                                      read_apis=read_apis, access_tokens=access_tokens)
                completion_called |= call["name"] == "call_api" and api_name == "supervisor__complete_task"
            except (KeyError, ValueError, RuntimeError, TypeError) as exc:
                succeeded = False
                result = {"error": str(exc)}
            stage["tool_calls"].append({
                "tool": call["name"], "api": api_name, "ok": succeeded,
            })
            messages.append(ModelMessage("tool", json.dumps(result, ensure_ascii=False, default=str),
                                         tool_call_id=call["id"]))
        if completion_called and world.task_completed():
            return "supervisor_complete", ""
    return "max_rounds", ""


def record_pre_review_evaluation(world, run):
    start = monotonic()
    try:
        world.save_state()
        # Score the saved snapshot in a separate interpreter so evaluator caches
        # cannot change the live AppWorld environment or reach the reviewer prompt.
        child_env = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "APPWORLD_ROOT",
                                                        "APPWORLD_CACHE") if name in os.environ}
        response = subprocess.run(
            [sys.executable, "-c", CHECKPOINT_EVALUATOR, run["task_id"], run["run_id"]],
            env=child_env, check=True, capture_output=True, text=True, timeout=60,
        )
        run["evaluation_before_review"] = json.loads(response.stdout.splitlines()[-1])
    except (OSError, RuntimeError, ValueError, IndexError, subprocess.SubprocessError) as exc:
        run["evaluation_before_review_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        run["evaluation_before_review_seconds"] = round(monotonic() - start, 3)


def evaluation_record(evaluation, include_checks=False):
    record = {"success": evaluation.success, "passed": evaluation.pass_count,
              "failed": evaluation.fail_count}
    if include_checks:
        record["checks"] = [
            {"requirement": check["requirement"], "passed": passed}
            for group, passed in ((evaluation.passes, True), (evaluation.failures, False))
            for check in group
        ]
    return record


def run_configuration(world, plan, adapter, run, max_rounds, *, review_checkpoint=False):
    catalog = {tool["name"]: tool for tool in world.requester.mcp.list_tools()}
    read_apis = {
        name for name in catalog
        if world.task.api_docs.get(name.split("__", 1)[0], {})
        .get(name.split("__", 1)[1], {}).get("method") == "GET"
    }
    access_tokens = {}
    context = {"task": world.task.instruction, "plan": plan}

    def stage(role):
        log = {"role": role, "model_calls": [], "tool_calls": []}
        run["stages"].append(log)
        uses_pro = role == "reviewer" or run["configuration"] == "R0"
        effort = GPT_EFFORT if uses_pro else DEEPSEEK_EFFORT
        role_adapter = ResponsesAdapter(reasoning_effort=effort) if uses_pro else adapter
        model = MeteredModel(role_adapter, log["model_calls"], effort)
        start = monotonic()
        try:
            stop, output = run_agent(world, context, model, log, max_rounds, catalog,
                                     read_apis, access_tokens, run["max_output_tokens_per_role_call"])
            log.update(stop_reason=stop, output=output)
        finally:
            log["duration_seconds"] = round(monotonic() - start, 3)
        return output

    for role in CONFIGURATIONS[run["configuration"]]:
        if role == "reviewer" and review_checkpoint:
            record_pre_review_evaluation(world, run)
        output = stage(role)
        if role == "research":
            context["research_handoff"] = output
        if role == "coding":
            context["coding_activity"] = run["stages"][-1]["tool_calls"]
        if role == "reviewer":
            try:
                correction = parse_review(output)
            except ValueError as exc:
                run["review_status"] = "invalid_or_missing_verdict"
                run["review_error"] = str(exc)
                return
            run["review_status"] = "correction_requested" if correction else "no_correction"
            if correction:
                context["reviewer_correction"] = correction
                stage("correction")


def run_task(task_id, configuration, repeat, args, adapter, plan_dir, output):
    run_id = f"axiom-{configuration.lower()}-{uuid4().hex[:12]}"
    path = output / f"{run_id}.json"
    run = {"run_id": run_id, "task_id": task_id, "scenario_id": task_id_to_generator_id(task_id),
           "configuration": configuration, "repeat": repeat, "max_rounds_per_role": args.max_rounds,
           "reasoning_efforts": {PRO_MODEL: GPT_EFFORT, DEFAULT_MODEL: DEEPSEEK_EFFORT},
           "max_output_tokens_per_role_call": args.max_output_tokens,
           "planner_calls": [], "stages": []}
    print(f"Starting {run_id} task={task_id} config={configuration} repeat={repeat}", flush=True)
    start = monotonic()
    try:
        artifacts = output / run_id
        with isolated_appworld(args.root, task_id, artifacts) as (api_url, api_pid):
            run["environment"] = {"api_url": api_url, "api_pid": api_pid,
                                  "artifacts": artifacts.name}
            with AppWorld(task_id=task_id, experiment_name=run_id,
                          remote_apis_url=api_url, remote_mcp_url="stdio") as world:
                plan_file = plan_dir / f"{task_id}-{PRO_MODEL}-{GPT_EFFORT}-plan.json"
                cached = get_plan(plan_file, world.task.instruction, run)
                run["plan_file"] = plan_file.name
                run["plan_sha256"] = sha256(json.dumps(
                    cached["plan"], ensure_ascii=False, sort_keys=True
                ).encode("utf-8")).hexdigest()
                run["plan_calls"] = cached["calls"]
                review_checkpoint = getattr(args, "review_checkpoint", False)
                run_configuration(world, cached["plan"], adapter, run, args.max_rounds,
                                  review_checkpoint=review_checkpoint)
                world.save_state()
                evaluation = world.evaluate()
                run["evaluation"] = evaluation_record(evaluation, include_checks=review_checkpoint)
    except Exception as exc:
        run["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        run["duration_seconds"] = round(monotonic() - start, 3)
        execution_calls = [call for stage in run["stages"] for call in stage["model_calls"]]
        run["actual_model_usage"] = summarize_usage(run["planner_calls"] + execution_calls)
        run["end_to_end_model_usage"] = summarize_usage(
            run.get("plan_calls", run["planner_calls"]) + execution_calls
        )
        temporary = path.with_suffix(".tmp")
        write_json(temporary, run)
        temporary.replace(path)
        print(f"Run record: {path}", flush=True)
    print(json.dumps({"task_id": task_id, "configuration": configuration,
                      "repeat": repeat, **run["evaluation"]}), flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id", nargs="?")
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--pilot", action="store_true", help="Run the Pilot candidate list")
    batch.add_argument("--hard-pilot", action="store_true", help="Compare C0 and R0 on hard Train tasks")
    batch.add_argument("--challenge", action="store_true", help="Run the fixed Test-Challenge comparison")
    parser.add_argument("--challenge-manifest", type=Path,
                        help="Use a specific Test-Challenge candidate manifest with --challenge")
    parser.add_argument("--resume-batch", help="Continue an existing Test-Challenge batch by ID")
    parser.add_argument("--config", nargs="+", choices=CONFIGURATIONS,
                        help="Defaults to C0 for one task, C0–C3 for --pilot, C0/R0 for paired batches")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2]
                        / "datasets" / "appworld")
    parser.add_argument("--max-rounds", type=int,
                        help="Optional per-role round limit for debugging (default: unlimited)")
    parser.add_argument("--max-output-tokens", type=int,
                        help="Output ceiling per execution call (default: 4096, or 16384 for paired batches)")
    parser.add_argument("--dry-run", action="store_true", help="Print the schedule without model calls")
    parser.add_argument("--review-checkpoint", action="store_true",
                        help="Score a saved snapshot before review and record checks in the final score")
    args = parser.parse_args()
    if args.challenge_manifest is not None and not args.challenge:
        parser.error("--challenge-manifest requires --challenge.")
    if args.resume_batch and (not args.challenge or args.challenge_manifest is not None):
        parser.error("--resume-batch requires --challenge and uses the batch's saved manifest.")
    paired = args.hard_pilot or args.challenge
    is_batch = args.pilot or paired
    if bool(args.task_id) == is_batch:
        parser.error("Provide one Train task ID, --pilot, --hard-pilot, or --challenge.")
    if args.repeats < 1 or (args.max_rounds is not None and args.max_rounds < 1):
        parser.error("--repeats and --max-rounds must be positive.")
    if args.max_output_tokens is not None and args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive.")
    if args.max_output_tokens is None:
        args.max_output_tokens = 16384 if paired else ROLE_OUTPUT_TOKENS
    args.root = args.root.resolve()
    root = args.root
    update_root(str(root))
    run_root = root / ("challenge-runs" if args.challenge else "hard-pilot-runs" if args.hard_pilot else
                       "formal-pilot-runs" if args.pilot else "test-runs")
    output = None
    if args.resume_batch:
        output = (run_root / args.resume_batch).resolve()
        if output.parent != run_root or not (output / "candidates.json").is_file():
            parser.error("The requested Test-Challenge batch does not have a saved manifest.")
    if is_batch:
        manifest_name = ("challenge-candidates.json" if args.challenge else
                         "hard-pilot-candidates.json" if args.hard_pilot else "pilot-candidates.json")
        manifest_path = output / "candidates.json" if output else args.challenge_manifest or root / manifest_name
        candidates = json.loads(manifest_path.read_text(encoding="utf-8"))
        task_ids = [entry["task_id"] for entry in candidates["tasks"]]
    else:
        task_ids = [args.task_id]
    split = "test_challenge" if args.challenge else "train"
    eligible_ids = set(load_task_ids(split, difficulty=3) if args.challenge else load_task_ids(split))
    if not task_ids or any(task_id not in eligible_ids for task_id in task_ids):
        parser.error(f"All candidates must be eligible tasks in {split}.")
    defaults = HARD_PILOT_CONFIGS if paired else PILOT_CONFIGS if args.pilot else ("C0",)
    configs = args.config or list(defaults)
    if output:
        if args.config and args.config != candidates["configurations"]:
            parser.error("--config must match the saved batch.")
        configs = candidates["configurations"]
        args.repeats = candidates["repeats"]
        args.review_checkpoint = candidates.get("review_checkpoint", args.review_checkpoint)
    schedule = [
        (task_id, repeat, config)
        for index, task_id in enumerate(task_ids)
        for repeat in range(1, args.repeats + 1)
        for config in (configs[::-1] if paired and (index + repeat - 1) % 2 else configs)
    ]
    if output:
        completed = set()
        for path in output.glob("axiom-*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if "error" in record or "evaluation" not in record:
                continue
            pair = (record["task_id"], record["repeat"], record["configuration"])
            if pair not in schedule or pair in completed:
                parser.error(f"Unexpected or duplicate evaluated run: {path.name}")
            if (record["max_rounds_per_role"], record["max_output_tokens_per_role_call"]) != (
                args.max_rounds, args.max_output_tokens
            ):
                parser.error(f"Run settings do not match the saved batch: {path.name}")
            completed.add(pair)
        schedule = [pair for pair in schedule if pair not in completed]
    if args.dry_run:
        print(json.dumps({
            "runs": len(schedule), "max_rounds_per_role": args.max_rounds,
            "max_output_tokens_per_role_call": args.max_output_tokens,
            "review_checkpoint": args.review_checkpoint,
            "schedule": schedule,
        }, indent=2))
        return
    if not schedule:
        print(f"Batch already complete: {output}", flush=True)
        return
    adapter = None
    if any(config != "R0" for config in configs):
        flash = ProviderRegistry.resolve("deepseek_flash")
        key = flash.resolve_api_key().strip()
        if not key:
            parser.error("Set DEEPSEEK_API_KEY for the Flash run.")
        adapter = DeepSeekAdapter(DeepSeekConfig(api_key=key, base_url=flash.base_url,
                                               model=DEFAULT_MODEL, reasoning_effort=DEEPSEEK_EFFORT))
    if paired and not pro_available():
        parser.error("Set MUZE_API_KEY for the paired comparison.")
    plan_dir = run_root / "plans"
    plan_dir.mkdir(parents=True, exist_ok=True)
    if output is None:
        output = run_root / uuid4().hex[:12]
        output.mkdir(parents=True)
        if paired:
            write_json(output / "candidates.json", {
                **candidates, "configurations": configs, "repeats": args.repeats,
                "planned_runs": len(schedule), "review_checkpoint": args.review_checkpoint,
            })
    print(f"Batch directory: {output}", flush=True)
    if args.resume_batch:
        print(f"Remaining runs: {len(schedule)}", flush=True)
    for task_id, repeat, config in schedule:
        run_task(task_id, config, repeat, args, adapter, plan_dir, output)


if __name__ == "__main__":
    main()
