"""Storage primitives shared across the independent CPU and CUDA jobs."""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime, timezone
import csv
import fcntl
import hashlib
import io
import json
import os
import random
import tempfile


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def atomic(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"Refusing a symlink as an output: {path.name}")
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix="."+path.name+"-")
    try:
        kw = {} if binary else {"encoding": "utf-8", "newline": ""}
        with os.fdopen(fd, "wb" if binary else "w", **kw) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def atomic_json(path, payload):
    with atomic(path) as f:
        json.dump(payload, f, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def atomic_torch(path, payload):
    import torch
    with atomic(path, binary=True) as f:
        torch.save(payload, f)


def atomic_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError("Refusing to publish an empty CSV")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with atomic(path) as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def seed_all(seed):
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise RuntimeError("Lock cannot be a symlink")
    with path.open("a") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A writer already holds this lock. Do not remove the lock.") from None
        yield


def check_files(folder, stamps):
    root = Path(folder).resolve()
    if not stamps:
        raise ValueError("Empty file digest set")
    for rel, ref in stamps.items():
        src = root / rel
        if (root not in src.resolve().parents or src.is_symlink() or not src.is_file()
                or sha256(src) != ref):
            raise ValueError(f"File missing or changed: {rel}")
