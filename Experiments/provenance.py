"""Small, dependency-free provenance and JSON helpers for experiment artifacts."""
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("torch", "numpy", "pandas", "pyarrow", "scikit-learn", "ollama")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def source_files():
    paths = []
    for directory in ("Architecture", "Training", "Experiments", "Scripts"):
        paths.extend(p for p in (ROOT / directory).rglob("*")
                     if p.is_file() and p.suffix in (".py", ".json") and "__pycache__" not in p.parts)
    paths.extend(p for p in (ROOT / "requirements.txt", ROOT / ".python-version") if p.is_file())
    return sorted(paths)


def source_hashes():
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_files()}


def capture():
    import torch

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            packages[package] = None
    files = source_hashes()
    try:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        driver = None
    return {
        "captured_at": now(), "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"), "source_files": files, "code_sha256": digest(files),
        "python": platform.python_version(), "platform": platform.platform(), "packages": packages,
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "nvidia_driver": driver,
        "determinism": {"algorithms": torch.are_deterministic_algorithms_enabled(),
                        "cudnn_deterministic": torch.backends.cudnn.deterministic,
                        "cudnn_benchmark": torch.backends.cudnn.benchmark,
                        "float32_matmul_precision": torch.get_float32_matmul_precision(),
                        "default_dtype": str(torch.get_default_dtype()),
                        "default_device": str(torch.get_default_device()),
                        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32},
    }


def runtime_identity(provenance):
    return {key: provenance.get(key) for key in ("code_sha256", "python", "packages", "cuda_runtime", "cudnn", "gpu", "cuda_devices", "nvidia_driver", "determinism")}


def archive_sources(directory):
    directory = Path(directory)
    with zipfile.ZipFile(directory / "source.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in source_files():
            archive.write(path, path.relative_to(ROOT).as_posix())
    installed = sorted({f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata['Name']})
    (directory / "environment.lock.txt").write_text("\n".join(installed) + "\n", encoding="utf-8")


def generation_provenance(path):
    sidecar = Path(path).parent / "config.json"
    if not sidecar.is_file():
        return {"available": False, "reason": "Legacy dataset has no generation config sidecar."}
    config = json.loads(sidecar.read_text(encoding="utf-8"))
    return {"available": True, "path": str(sidecar.resolve()), "sha256": sha256(sidecar),
            "metadata": {key: config[key] for key in
                         ("status", "model", "prompt_version", "generation_parameters", "created_at", "identity",
                          "data_sha256", "examples", "counts", "semantic_review_performed", "label_verification", "generation_runtime")
                         if key in config}}
