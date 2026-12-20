"""Record the installed task splits and exercise one Train task without a model."""

import argparse
import json
import subprocess
from importlib.metadata import distribution
from pathlib import Path
from random import Random
from uuid import uuid4

from appworld import AppWorld, load_task_ids, update_root
from appworld.task import task_id_to_generator_id


REPO = Path(__file__).resolve().parents[2]
SPLITS = ("train", "dev", "test_normal", "test_challenge")


def write_pilot_candidates(root):
    seed = 42
    rng = Random(seed)
    used_scenarios = set()
    candidates = []
    for difficulty in (1, 2, 3):
        task_ids = sorted(load_task_ids("train", difficulty=difficulty))
        rng.shuffle(task_ids)
        selected = 0
        for task_id in task_ids:
            scenario = task_id_to_generator_id(task_id)
            if scenario in used_scenarios:
                continue
            candidates.append({"task_id": task_id, "scenario_id": scenario, "difficulty": difficulty})
            used_scenarios.add(scenario)
            selected += 1
            if selected == 4:
                break
    configurations = ["C0", "C1", "C2", "C3"]
    path = root / "pilot-candidates.json"
    path.write_text(json.dumps({
        "status": "draft",
        "seed": seed,
        "tasks": candidates,
        "configurations": configurations,
        "planned_runs": len(candidates) * len(configurations),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Pilot candidates ({len(candidates)}): {path}")


def write_hard_pilot_candidates(root):
    seed = 42
    previous = json.loads((root / "pilot-candidates.json").read_text(encoding="utf-8"))
    seen = {entry["task_id"] for entry in previous["tasks"]}
    eligible = sorted(set(load_task_ids("train", difficulty=3)) - seen)
    Random(seed).shuffle(eligible)
    tasks = [
        {"task_id": task_id, "scenario_id": task_id_to_generator_id(task_id), "difficulty": 3}
        for task_id in eligible
    ]
    path = root / "hard-pilot-candidates.json"
    path.write_text(json.dumps({
        "kind": "hard-pilot", "split": "train", "seed": seed,
        "selection": "All difficulty-3 Train tasks absent from the first Pilot",
        "tasks": tasks, "configurations": ["C0", "R0"], "planned_runs": 2 * len(tasks),
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Hard Pilot candidates ({len(tasks)}): {path}")


def smoke(task_id, api_url, mcp_url):
    experiment = f"axiom-preflight-{uuid4().hex[:12]}"
    write_experiment = experiment + "-write"
    reset_experiment = experiment + "-reset"
    options = {"task_id": task_id, "remote_apis_url": api_url, "remote_mcp_url": mcp_url}
    with AppWorld(experiment_name=write_experiment, **options) as world:
        if world.task_completed():
            raise RuntimeError("The initial task state is already marked complete.")
        world.requester.request("supervisor", "complete_task")
        if not world.task_completed():
            raise RuntimeError("The sandbox state did not reflect the supervisor tool call.")
    with AppWorld(experiment_name=reset_experiment, **options) as world:
        if world.task_completed():
            raise RuntimeError("Task reset retained the completion marker from the previous run.")
        tracker = world.evaluate()
        return {
            "task_id": task_id,
            "write_experiment": write_experiment,
            "evaluation_experiment": reset_experiment,
            "transport": "mcp" if mcp_url else "local",
            "state_reset_verified": True,
            "baseline_task_success": tracker.success,
            "passed_tests": tracker.pass_count,
            "failed_tests": tracker.fail_count,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "datasets" / "appworld")
    parser.add_argument("--manifest-only", action="store_true", help="Read split and Pilot IDs only")
    parser.add_argument("--api-url", help="AppWorld API server URL")
    parser.add_argument("--mcp-url", help="MCP server base URL or 'stdio'")
    args = parser.parse_args()
    if bool(args.api_url) != bool(args.mcp_url):
        parser.error("--api-url and --mcp-url must be given together")
    root = args.root.resolve()
    update_root(str(root))
    package = distribution("appworld")
    direct_url = json.loads(package.read_text("direct_url.json") or "{}")
    manifest = {
        "appworld_version": package.version,
        "appworld_commit": direct_url.get("vcs_info", {}).get("commit_id"),
        "data_version": (root / "data" / "version.txt").read_text(encoding="utf-8").strip(),
        "axiom_commit": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        "splits": {},
    }
    for split in SPLITS:
        ids = load_task_ids(split)
        manifest["splits"][split] = {
            "count": len(ids),
            "scenario_count": len({task_id_to_generator_id(task_id) for task_id in ids}),
            "task_ids": ids,
        }
    path = root / "split-manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print({split: data["count"] for split, data in manifest["splits"].items()})
    print(f"Manifest: {path}")
    write_pilot_candidates(root)
    write_hard_pilot_candidates(root)
    if args.manifest_only:
        return
    task_id = manifest["splits"]["train"]["task_ids"][0]
    result = smoke(task_id, args.api_url, args.mcp_url)
    path = root / f"preflight-{result['transport']}.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
