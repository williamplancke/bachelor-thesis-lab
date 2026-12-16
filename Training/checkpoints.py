"""Atomic, local training-state checkpoints, separate from final run artifacts."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import tempfile
import threading
import zipfile

import numpy as np
import torch

from Architecture.Tokenizers.WordTokenizer import Tokenizer as WordTokenizer
from Architecture.Tokenizers.BytePairTokenizer import SubwordBPETokenizer
from Experiments.provenance import digest, now


class TrainingPaused(Exception):
    def __init__(self, checkpoint=None, updates=0):
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.updates = updates
        super().__init__(f"Training paused safely after {updates} updates. Checkpoint: {self.checkpoint or 'between stages'}")


def data_hash(frame, label_column):
    selected = frame[["text", label_column]].rename(columns={label_column: "intent"})
    return hashlib.sha256(selected.to_json(orient="split", index=False, force_ascii=False).encode()).hexdigest()


def tokenizer_config(tokenizer):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tokenizer.json"
        tokenizer.save(path)
        return json.loads(path.read_text(encoding="utf-8"))


def restore_tokenizer(config):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tokenizer.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        if config.get("type", "word") == "word":
            return WordTokenizer.load(path)
        if config.get("type") == "subword_bpe":
            tokenizer = SubwordBPETokenizer()
            tokenizer.load(path)
            return tokenizer
    raise ValueError("Unsupported checkpoint tokenizer.")


def rng_state():
    numpy = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": {"name": numpy[0], "keys": torch.from_numpy(numpy[1].astype("int64")),
                      "position": int(numpy[2]), "has_gauss": int(numpy[3]), "cached_gaussian": float(numpy[4])},
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all()}


def restore_rng(state):
    random.setstate(state["python"])
    numpy = state["numpy"]
    np.random.set_state((numpy["name"], numpy["keys"].numpy().astype("uint32"),
                         numpy["position"], numpy["has_gauss"], numpy["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state_all(state["torch_cuda"])


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


class CheckpointStore:
    def __init__(self, directory, binding, on_checkpoint=None, identity=None):
        self.directory = Path(directory)
        self.path = self.directory / "latest.pt"
        self.binding = binding
        self.on_checkpoint = on_checkpoint
        self.identity = identity

    def load(self, rows, budget):
        if not self.path.exists():
            return None
        with zipfile.ZipFile(self.path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Training checkpoint CRC check failed.")
        # Only tensors/primitives are stored, including NumPy RNG keys as a tensor.
        saved = torch.load(self.path, map_location="cpu", weights_only=True)
        if saved.get("format_version") != 1 or saved.get("binding") != self.binding:
            raise ValueError("Training checkpoint settings, data, parent, code, or runtime changed.")
        if saved.get("identity") is not None and digest(saved["identity"]) != saved["binding"]:
            raise ValueError("Training checkpoint identity metadata changed.")
        state = saved["progress"]
        position, epoch, order = state["position"], state["epoch"], state["order"]
        updates = state["training_updates"]
        if (type(position) is not int or not 0 <= position <= rows or type(epoch) is not int or epoch < 0
                or type(updates) is not int or not 0 <= updates <= budget
                or len(state["history"]) != epoch
                or updates != sum(row["epoch_updates"] for row in state["history"]) + position):
            raise ValueError("Invalid training checkpoint cursor/history.")
        if order is None:
            if position != 0:
                raise ValueError("Missing checkpoint shuffle order.")
        elif (len(order) != rows or any(type(index) is not int for index in order)
              or sorted(order) != list(range(rows))):
            raise ValueError("Invalid checkpoint shuffle permutation.")
        if self.on_checkpoint:
            self.on_checkpoint(self.path, updates, cursor=(epoch, position), restored=True)
        return saved

    def save(self, model, optimizer, tokenizer, labels, progress):
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = {"format_version": 1, "binding": self.binding, "identity": self.identity,
                   "model": cpu_copy(model.state_dict()), "optimizer": cpu_copy(optimizer.state_dict()),
                   "tokenizer": tokenizer, "labels": labels, "progress": progress, "rng": rng_state()}
        # Same-filesystem replacement exposes either the old or the complete new ZIP.
        descriptor, name = tempfile.mkstemp(prefix=".writing-", suffix=".pt", dir=self.directory)
        try:
            with os.fdopen(descriptor, "wb") as file:
                torch.save(payload, file)
                file.flush()
                os.fsync(file.fileno())
            os.replace(name, self.path)
        finally:
            Path(name).unlink(missing_ok=True)
        if self.on_checkpoint:
            self.on_checkpoint(self.path, progress["training_updates"],
                               cursor=(progress["epoch"], progress["position"]), restored=False)
        return self.path

    def clear(self):
        self.path.unlink(missing_ok=True)
        # Only remove files owned by this store, never arbitrary user files.
        for path in self.directory.glob(".writing-*.pt"):
            path.unlink(missing_ok=True)
        if self.directory.exists() and not any(self.directory.iterdir()):
            self.directory.rmdir()


class PauseControl:
    def __init__(self, batch_directory):
        self.path = Path(batch_directory).resolve() / "PAUSE.json"
        self._signal_requested = False

    def request(self, mode="update"):
        if mode not in ("update", "run"):
            raise ValueError("Pause mode must be update or run.")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(prefix=".pause-", suffix=".json", dir=self.path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as file:
                json.dump({"mode": mode, "requested_at": now()}, file)
            os.replace(name, self.path)
        finally:
            Path(name).unlink(missing_ok=True)

    def mode(self):
        if self._signal_requested:
            # Persist at a normal Python polling point, never from inside the signal handler.
            self.request("update")
            self._signal_requested = False
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))["mode"]
        except FileNotFoundError:
            return None
        if value not in ("update", "run"):
            raise ValueError("Invalid PAUSE.json request; inspect it before proceeding.")
        return value

    def clear(self):
        self.path.unlink(missing_ok=True)
        self._signal_requested = False

    @contextmanager
    def signals(self):
        """The handler only requests a pause. Never serialize mid-optimizer-step."""
        if threading.current_thread() is not threading.main_thread():
            yield
            return
        handled = [signal.SIGINT, signal.SIGTERM]
        if hasattr(signal, "SIGBREAK"):
            handled.append(signal.SIGBREAK)
        previous = {sig: signal.getsignal(sig) for sig in handled}
        interrupted = False

        def handler(signum, frame):
            nonlocal interrupted
            if interrupted:
                raise KeyboardInterrupt("Forced abort; only the last atomic checkpoint can be resumed.")
            interrupted = True
            self._signal_requested = True
            try:
                os.write(2, b"\nPause requested; waiting for a safe checkpoint. Press Ctrl+C again to abort immediately.\n")
            except OSError:
                pass  # A closed stderr must not turn a safe request into a mid-step exception.

        try:
            for sig in handled:
                signal.signal(sig, handler)
            yield
        finally:
            for sig, old_handler in previous.items():
                signal.signal(sig, old_handler)
