"""Run an isolated, no-tools comparison on frozen HLE-Diamond question IDs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
from time import monotonic

import pyarrow.parquet as pq

from experiments.agent_architectures import CONFIGURATIONS
from experiments.hle_architectures import run_question
from src.deepseek.api_adapter import DeepSeekAdapter, DeepSeekConfig
from src.model_adapter.base import ModelMessage
from src.model_adapter.responses import ResponsesAdapter, pro_available
from src.tools.providers import ProviderRegistry


MODEL_IDS = ("deepseek-flash", "gpt-6.1-sol")


def run_one(item, model, make_adapter, destination, max_output_tokens):
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        if (previous["id"], previous.get("max_output_tokens", 16384)) != (item["id"], max_output_tokens):
            raise ValueError(f"Existing record has a different question or budget: {destination}")
        if "error" not in previous:
            return
    start = monotonic()
    record = {"id": item["id"], "model": model, "max_output_tokens": max_output_tokens}
    prompt = item["question"] + (
        "\n\nSolve the problem independently. End with a line beginning 'Final answer:' "
        "followed by your answer. For multiple choice, give the option letter."
    )
    try:
        response = make_adapter().chat([ModelMessage("user", prompt)], max_tokens=max_output_tokens)
        record.update(answer=response.content, usage=response.usage,
                      reported_model=response.model, reported_effort=response.reasoning_effort,
                      stop=response.finish_reason)
    except (OSError, RuntimeError, ValueError) as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["seconds"] = round(monotonic() - start, 3)
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(destination.stem, record.get("stop", "error"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-output-tokens", type=int, default=16384)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--model", choices=MODEL_IDS, help="Run only this model; defaults to both")
    modes.add_argument("--config", nargs="+", choices=CONFIGURATIONS,
                       help="Run the selected role architectures with a shared plan")
    parser.add_argument("--dry-run", action="store_true", help="Validate the frozen questions without model calls")
    args = parser.parse_args()
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    with args.parquet.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != manifest["source_sha256"]:
            parser.error("The parquet file does not match the frozen manifest.")
    rows = pq.read_table(args.parquet, columns=["id", "question"]).to_pylist()
    questions = {row["id"]: row for row in rows}
    question_ids = manifest["question_ids"]
    configs = tuple(dict.fromkeys(args.config or ()))
    selected_models = (args.model,) if args.model else MODEL_IDS
    if len(question_ids) != len(set(question_ids)) or set(question_ids) - questions.keys():
        parser.error("The manifest contains duplicate or unknown question IDs.")
    if args.dry_run:
        plan = {"questions": len(question_ids), "runs": len(configs or selected_models) * len(question_ids),
                "max_output_tokens": args.max_output_tokens}
        if configs:
            plan["configurations"] = configs
        else:
            plan["models"] = selected_models
        print(json.dumps(plan))
        return
    if "deepseek-flash" in selected_models:
        flash = ProviderRegistry.resolve("deepseek_flash")
        flash_key = flash.resolve_api_key().strip()
        if not flash_key:
            parser.error("Set DEEPSEEK_API_KEY.")
    if "gpt-6.1-sol" in selected_models and not pro_available():
        parser.error("Set MUZE_API_KEY.")

    def flash_adapter():
        return DeepSeekAdapter(DeepSeekConfig(
            api_key=flash_key, base_url=flash.base_url, model="deepseek-flash",
            reasoning_effort="max", request_timeout=480 if args.max_output_tokens > 16384 else 240,
        ))

    models = {
        "deepseek-flash": flash_adapter,
        "gpt-6.1-sol": lambda: ResponsesAdapter(reasoning_effort="high"),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        if configs:
            jobs = [pool.submit(run_question, questions[qid], index, configs, models, args.output,
                                args.max_output_tokens)
                    for index, qid in enumerate(question_ids, 1)]
            completed = [job.result() for job in jobs]
            if not all(completed):
                raise SystemExit("Some HLE architecture runs failed; rerun to resume.")
            return
        pending = [
            pool.submit(run_one, questions[qid], model, models[model],
                        args.output / f"{index:02d}-{model}.json", args.max_output_tokens)
            for index, qid in enumerate(manifest["question_ids"], 1)
            for model in selected_models
        ]
        for job in pending:
            job.result()


if __name__ == "__main__":
    main()
