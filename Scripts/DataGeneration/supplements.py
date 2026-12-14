"""Contrastive classification supplements. Default is plan-only; no held-out text used."""
import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import re

import ollama
import pandas as pd

from Experiments.common import PROJECT_ROOT
from Experiments.provenance import atomic_json, digest, now, sha256
from Scripts.DataGeneration.text_classification import training_partition, thinking_options
from Training.device import require_cuda

SPECS = {
    "AG-News": PROJECT_ROOT / "Experiments/finetuning/specs/ag_news_supplement.json",
    "SST-2": PROJECT_ROOT / "Experiments/finetuning/specs/sst2_supplement.json",
}


def canonical(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def prompt_for(spec, settings, label, count, offset, previous):
    tasks = spec["coverage"][str(label)]
    slots = [tasks[(offset + i) % len(tasks)] for i in range(count)]
    return (
        f"Generate exactly {count} NEW synthetic training examples for {settings['name']}.\n"
        f"TARGET: {settings['labels'][label]}\n"
        f"Target definition: {settings['definitions'][label]}\n"
        f"All category boundaries (reference only): {json.dumps(dict(zip(settings['labels'], settings['definitions'])))}\n"
        f"{spec['instructions']}\n"
        f"Batch style: {spec['styles'][(offset // spec['batch_size']) % len(spec['styles'])]}\n"
        f"One coverage task per requested example: {json.dumps(slots)}\n"
        f"Use at most {spec['max_words']} words and {spec['max_characters']} characters per text.\n"
        "Return examples with text and a short label_cue of at most eight words identifying the actual textual evidence. "
        "The cue must not invent context absent from the text. No other fields.\n"
        f"Do not copy or trivially rephrase these earlier generated outputs: {json.dumps(previous[-12:])}"
    )


def valid_candidates(content, count, spec, settings, blocked, seen):
    data = json.loads(content)
    rows = data.get("examples") if isinstance(data, dict) else None
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"Expected exactly {count} examples.")
    accepted, reasons = [], Counter()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"text", "label_cue"}:
            reasons["schema"] += 1
            continue
        text, cue = row["text"], row["label_cue"]
        if not isinstance(text, str) or not text.strip() or not isinstance(cue, str) or not cue.strip():
            reasons["empty_or_invalid"] += 1
            continue
        text, cue = text.strip(), cue.strip()
        key = canonical(text)
        if (not key or len(text) > spec["max_characters"] or len(text.split()) > spec["max_words"]
                or re.match(r"^\d+[.)]\s", text)
                or any(text.casefold().startswith(name.casefold() + ":") for name in settings["labels"])
                or re.search(r"\[(?:name|insert|placeholder)[^\]]*\]", text, re.I)):
            reasons["invalid_text"] += 1
        elif key in blocked:
            reasons["training_overlap"] += 1
        elif key in seen:
            reasons["generated_duplicate"] += 1
        else:
            accepted.append({"text": text, "label_cue": cue})
            seen.add(key)
    return accepted, dict(reasons)


def assert_gpu_model(model):
    matches = [m for m in ollama.ps().models if m.model == model]
    if not matches or matches[0].size_vram < matches[0].size:
        raise RuntimeError("Supplement generation requires a fully GPU-resident Ollama model; CPU offload is refused.")


def generate(dataset, output=None, generate=False, resume=False):
    spec_path = SPECS[dataset]
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    settings = import_module(f"Scripts.DataGeneration.{dataset}.settings").SETTINGS
    output = Path(output) if output else PROJECT_ROOT / "Data" / dataset / "finetuning_supplement_v1"
    plan = {"dataset": dataset, "model": spec["model"], "output": str(output),
            "total_examples": spec["examples_per_class"] * len(settings["labels"]),
            "examples_per_class": spec["examples_per_class"], "generate": generate}
    print(json.dumps(plan, indent=2), flush=True)
    if not generate:
        return plan
    require_cuda()
    real, _ = training_partition(settings)  # Holdout is never supplied to generation or adaptive filtering.
    original_path = PROJECT_ROOT / "Data" / dataset / "synthetic_train_with_definition/data.parquet"
    original = pd.read_parquet(original_path)
    blocked = {canonical(text) for frame in (real, original) for text in frame["text"]}
    models = {m.model: m for m in ollama.list().models}
    if spec["model"] not in models:
        raise ValueError(f"Install the declared model first: {spec['model']}")
    identity = {"spec_sha256": sha256(spec_path), "runner_sha256": sha256(__file__),
                "real_source_sha256": sha256(PROJECT_ROOT / "Data" / dataset / "train-00000-of-00001.parquet"),
                "replay_sha256": sha256(original_path), "model_digest": models[spec["model"]].digest,
                "settings_sha256": digest(settings)}
    if output.exists():
        if not resume:
            raise FileExistsError(f"Refusing existing output: {output}; explicit --resume is required.")
        config = json.loads((output / "config.json").read_text(encoding="utf-8"))
        if config["identity"] != identity:
            raise ValueError("Resume source/spec/model/runner changed.")
        rows = json.loads((output / "candidates.json").read_text(encoding="utf-8"))
    else:
        output.mkdir(parents=True, exist_ok=False)
        rows = []
        config = {"dataset": dataset, "identity": identity, "specification": spec, "model": spec["model"],
                  "prompt_version": spec["version"], "created_at": now(), "next_seed": spec["seed"],
                  "semantic_review_performed": False, "label_verification": "generator-assigned",
                  "validation_and_test_used_for_generation": False,
                  "coverage_policy": "fixed class boundaries/tasks; not selected from validation errors"}
        atomic_json(output / "candidates.json", rows)
    config["status"] = "in_progress"
    atomic_json(output / "config.json", config)
    ollama.generate(model=spec["model"], prompt="", keep_alive="30m", options={"num_ctx": 8192, "num_gpu": 999})
    assert_gpu_model(spec["model"])
    seen = {canonical(row["text"]) for row in rows}
    if len(seen) != len(rows) or seen & blocked:
        raise ValueError("Saved supplement contains duplicates/training overlaps.")
    try:
        for label in range(len(settings["labels"])):
            while sum(row["label"] == label for row in rows) < spec["examples_per_class"]:
                current = [r["text"] for r in rows if r["label"] == label]
                wanted = min(spec["batch_size"], spec["examples_per_class"] - len(current))
                collected = []
                for attempt in range(spec["max_retries"] + 1):
                    count = wanted - len(collected)
                    prompt = prompt_for(spec, settings, label, count, len(current) + len(collected), current + [r["text"] for r in collected])
                    item = {"type": "object", "properties": {"text": {"type": "string", "minLength": 1,
                            "maxLength": spec["max_characters"]}, "label_cue": {"type": "string", "minLength": 1,
                            "maxLength": 120}}, "required": ["text", "label_cue"], "additionalProperties": False}
                    schema = {"type": "object", "properties": {"examples": {"type": "array", "items": item,
                              "minItems": count, "maxItems": count}}, "required": ["examples"], "additionalProperties": False}
                    seed = config["next_seed"]
                    config["next_seed"] += 1
                    atomic_json(output / "config.json", config)
                    response = ollama.chat(model=spec["model"], messages=[{"role": "user", "content": prompt}],
                        format=schema, **thinking_options(spec["model"]), keep_alive="30m",
                        options={"seed": seed, "temperature": spec["temperature"], "num_predict": 1600,
                                 "num_ctx": 8192, "num_gpu": 999})
                    assert_gpu_model(spec["model"])
                    try:
                        accepted, rejected = valid_candidates(response.message.content, count, spec, settings, blocked, seen)
                    except (ValueError, TypeError) as error:
                        accepted, rejected = [], {"invalid_response": str(error)}
                    collected.extend({**row, "label": label, "seed": seed} for row in accepted)
                    with (output / "generation_log.jsonl").open("a", encoding="utf-8") as file:
                        file.write(json.dumps({"label": label, "seed": seed, "prompt": prompt,
                                               "response": response.message.content, "rejections": rejected,
                                               "accepted": len(accepted)}, ensure_ascii=False) + "\n")
                    if len(collected) == wanted:
                        break
                else:
                    raise ValueError(f"Bounded retries exhausted for {settings['labels'][label]}.")
                rows.extend(collected)
                atomic_json(output / "candidates.json", rows)
                temporary = output / "data.tmp.parquet"
                pd.DataFrame([{k: row[k] for k in ("text", "label")} for row in rows]).astype({"label": "int64"}).to_parquet(temporary, index=False)
                temporary.replace(output / "data.parquet")
                print(f"{dataset}/{settings['labels'][label]}: {len(current) + wanted}/{spec['examples_per_class']}", flush=True)
        config.update(status="completed_unreviewed", completed_at=now(), examples=len(rows),
                      counts=dict(Counter(str(row["label"]) for row in rows)),
                      data_sha256=sha256(output / "data.parquet"))
        config.pop("error", None)
    except BaseException as error:
        config.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        atomic_json(output / "config.json", config)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=tuple(SPECS), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    return generate(args.dataset, args.output, args.generate, args.resume)


if __name__ == "__main__":
    main()
