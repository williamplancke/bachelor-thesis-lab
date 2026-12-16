"""Persistent work graph: resume completed stages, never silently reuse stale runs."""
from copy import deepcopy
import json
from pathlib import Path
import zipfile

from Architecture.Classifier import architecture_config
from Experiments.provenance import atomic_json, digest, now, sha256, archive_sources, runtime_identity
from Training.checkpoints import PauseControl, TrainingPaused

ARTIFACTS = ("config.json", "metrics.json", "history.json", "tokenizer.json", "model.pt")


def base_settings(params):
    architecture, model = architecture_config(params)
    return {"architecture": architecture, "architecture_params": model,
            "sequence_length": params["sequence_length"], "tokenizer_instance": params["tokenizer_instance"],
            "tokenizer_params": params.get("tokenizer_params", {}), "learning_rate": params["learning_rate"],
            "budget": {"max_updates": params["max_updates"]} if params.get("max_updates") is not None
            else {"epochs": params["epochs"]}}


def identity(params):
    version = params["version"]
    roles = ["real_train", "validation"]
    if version != "real":
        roles.append("synthetic")
    if version == "fake-finetuned":
        roles.append("supplement")
    frames = params.get("input_fingerprints", {}).get("frames", {})
    return {"format_version": 1, "dataset": params["dataset"], "version": version,
            "seed": params["seed"], "settings": base_settings(params),
            "inputs": {role: frames.get(role) for role in roles},
            "supplement_fraction": params.get("requested_supplement_fraction") if version == "fake-finetuned" else None,
            "parent_condition_id": params.get("parent_condition_id"),
            "phase": params.get("experiment_phase", "development"),
            "protocol_sha256": params.get("protocol_sha256"),
            "code_sha256": params.get("reproducibility", {}).get("code_sha256")}


def condition_id(params):
    return digest(identity(params))[:24]


def plan_conditions(specs, config, audit, metadata, continuation_settings):
    """Plan every stage, including implicit synthetic parents, as pending work."""
    planned = {}
    for spec in specs:
        params = {**deepcopy(spec), **metadata,
                  "input_fingerprints": {"frames": {
                      role: stats["sha256"] for role, stats in audit["datasets"][spec["dataset"]]["frames"].items()}}}
        params["base_settings"] = base_settings(params)
        if spec["version"] == "real":
            planned[condition_id(params)] = params
            continue
        parent = {**params, "version": "fake", "training_stage": "initial"}
        parent_id = condition_id(parent)
        planned[parent_id] = parent
        if spec["version"] != "fake":
            count = audit["datasets"][spec["dataset"]]["frames"]["synthetic"]["rows"]
            params.update(continuation_settings(spec, config.get("finetuning", {}), count))
            params["parent_condition_id"] = parent_id
            if spec["version"] == "fake-finetuned":
                params["requested_supplement_fraction"] = config.get("finetuning", {}).get("supplement_fraction", 0.2)
            planned[condition_id(params)] = params
    return planned


def artifact_hashes(path, expected_id=None):
    """Validate complete atomic publications, including the checkpoint ZIP CRCs."""
    path = Path(path)
    for name in ARTIFACTS:
        if not (path / name).is_file():
            raise ValueError(f"Incomplete saved run: {path / name}")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if expected_id is not None and (config.get("condition_id") != expected_id or condition_id(config) != expected_id):
        raise ValueError(f"Run identity mismatch: {path}")
    for name in ("metrics.json", "history.json", "tokenizer.json"):
        json.loads((path / name).read_text(encoding="utf-8"))
    with zipfile.ZipFile(path / "model.pt") as archive:
        if archive.testzip() is not None:
            raise ValueError(f"Corrupt checkpoint: {path}")
    return {name: sha256(path / name) for name in ARTIFACTS}


def verify_completed(entry):
    hashes = artifact_hashes(entry["run_dir"], entry["condition_id"])
    if hashes != entry["artifacts"]:
        raise ValueError(f"Saved artifacts changed: {entry['run_dir']}")
    return Path(entry["run_dir"])


class PersistentBatch:
    def __init__(self, directory, plan, config, audit, provenance, train_fn,
                 checkpoint_every=10000, resume=False):
        self.directory = Path(directory).resolve()
        self.plan = plan
        self.matrix = deepcopy(config)
        self.audit = audit
        self.train_fn = train_fn
        self.provenance = provenance
        self.signature = digest({"config": config, "conditions": sorted(plan),
                                 "runtime": runtime_identity(provenance),
                                 "inputs": {d: {"frames": {k: v["sha256"] for k, v in data["frames"].items()},
                                                "files": data["files"]}
                                            for d, data in audit["datasets"].items()}})
        self.path = self.directory / "manifest.json"
        self.lock = self.directory / ".lock"
        if type(checkpoint_every) is not int or checkpoint_every < 1:
            raise ValueError("checkpoint_every must be a positive integer.")
        self.checkpoint_every = checkpoint_every
        self.resume = resume
        self.pause = PauseControl(self.directory)

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            self.lock.open("x").close()
        except FileExistsError:
            raise RuntimeError(f"Batch is locked: {self.lock}. If the previous process died, remove this stale lock manually.")
        try:
            if self.path.is_file():
                self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
                if self.manifest["signature"] != self.signature:
                    raise ValueError("Batch settings, input hashes, code, or runtime changed; use a new batch directory.")
                for name, expected in self.manifest["archive_hashes"].items():
                    if sha256(self.directory / name) != expected:
                        raise ValueError(f"Batch provenance archive changed: {name}")
                for entry in self.manifest["conditions"].values():
                    if entry["status"] == "running":
                        entry.update(status="pending", error="Previous process interrupted; will recover publication or resume the latest atomic training checkpoint.")
            else:
                self.manifest = {"format_version": 1, "created_at": now(), "signature": self.signature,
                                 "config": config_copy(self.plan, self.provenance), "matrix": self.matrix,
                                 "reproducibility": self.provenance,
                                 "conditions": {cid: {"condition_id": cid, "identity": identity(params),
                                                      "params": params, "status": "pending",
                                                      "run_dir": str(self.directory / "runs" / cid)}
                                                for cid, params in self.plan.items()}}
                archive_sources(self.directory)
                atomic_json(self.directory / "preflight.json", self.audit)
                self.manifest["archive_hashes"] = {name: sha256(self.directory / name) for name in
                                                   ("source.zip", "environment.lock.txt", "preflight.json")}
            if self.resume:
                self.pause.clear()  # Only after obtaining the lock; never cancel a live worker's pause request.
            self.save()
        except BaseException:
            self.lock.unlink()
            raise
        print(f"Batch manifest: {self.path}", flush=True)
        return self

    def save(self):
        self.manifest["updated_at"] = now()
        atomic_json(self.path, self.manifest)

    def execute(self, frame, validation, params, **kwargs):
        if self.pause.mode():
            raise TrainingPaused()
        params = deepcopy(params)
        parent = kwargs.get("checkpoint")
        if parent is not None:
            parent_config = json.loads((Path(parent) / "config.json").read_text(encoding="utf-8"))
            params["parent_condition_id"] = parent_config["condition_id"]
            parent_entry = self.manifest["conditions"].get(params["parent_condition_id"])
            if parent_entry is None or parent_entry["status"] != "completed" or verify_completed(parent_entry) != Path(parent).resolve():
                raise ValueError("Continuation parent is not a verified completed stage in this batch.")
        cid = condition_id(params)
        if cid not in self.manifest["conditions"]:
            raise ValueError(f"Unexpected work item {cid}; execution differs from the preflight plan.")
        entry = self.manifest["conditions"][cid]
        if entry["status"] == "completed":
            print(f"Reuse completed {cid}", flush=True)
            return verify_completed(entry)
        destination = Path(entry["run_dir"])
        # Crash after atomic publication but before manifest update: recover, never overwrite.
        if destination.exists():
            entry["artifacts"] = artifact_hashes(destination, cid)
            entry.update(status="completed", completed_at=now(), recovered=True)
            entry.pop("checkpoint", None)
            self.save()
            return destination
        entry.update(status="running", started_at=now(), error=None)
        self.save()
        checkpoint_dir = self.directory / "checkpoints" / cid

        def checkpoint_written(path, updates, *, cursor, restored):
            checksum = sha256(path)
            previous = entry.get("checkpoint")
            if restored and previous:
                old_cursor = tuple(previous["cursor"])
                if (updates < previous["updates"] or tuple(cursor) < old_cursor
                        or (updates == previous["updates"] and tuple(cursor) == old_cursor
                            and checksum != previous["sha256"])):
                    raise ValueError("Training checkpoint changed or rolled back since the manifest update.")
            if restored:
                entry.setdefault("resume_events", []).append({"at": now(), "updates": updates, "cursor": list(cursor)})
            entry["checkpoint"] = {"path": str(Path(path).resolve()), "updates": updates,
                                   "cursor": list(cursor), "sha256": checksum}
            self.save()

        try:
            if entry.get("checkpoint") and not (checkpoint_dir / "latest.pt").is_file():
                raise ValueError("Recorded training checkpoint is missing; refusing to restart the stage from scratch.")
            saved = Path(self.train_fn(frame, validation, {**params, "condition_id": cid},
                                       run_dir=destination, checkpoint_dir=checkpoint_dir,
                                       checkpoint_every=self.checkpoint_every,
                                       pause_requested=lambda: self.pause.mode() == "update",
                                       on_checkpoint=checkpoint_written, **kwargs)).resolve()
            if saved != destination:
                raise ValueError("Trainer returned a destination outside the batch work item.")
            entry["artifacts"] = artifact_hashes(saved, cid)
            entry.update(status="completed", completed_at=now())
            entry.pop("checkpoint", None)
            self.save()
        except TrainingPaused:
            entry.update(status="paused", paused_at=now(), error=None)
            self.save()
            raise
        except BaseException as error:
            entry.update(status="failed", error=f"{type(error).__name__}: {error}")
            self.save()
            raise
        if self.pause.mode():
            raise TrainingPaused(updates=json.loads((saved / "config.json").read_text())["training_updates"])
        return saved

    def __exit__(self, *exc):
        self.lock.unlink(missing_ok=True)


def config_copy(plan, provenance):
    return {"phase": next(iter(plan.values())).get("experiment_phase", "development") if plan else "development",
            "code_sha256": provenance["code_sha256"]}
