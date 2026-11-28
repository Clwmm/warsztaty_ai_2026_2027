"""Disk cache for slow results (embeddings, out-of-fold probabilities)."""
import os
import pickle
from pathlib import Path

# Default: banking77/cache next to pyproject.toml (assumes the editable install); override with BANKING77_CACHE.
CACHE_DIR = Path(os.environ.get("BANKING77_CACHE", Path(__file__).resolve().parents[2] / "cache"))


def cached(name, compute):
    """Return compute() and store it in CACHE_DIR/<name>.pkl; later calls load the file.

    The file is not invalidated automatically: delete it after changing anything compute() depends on
    that is not part of `name` (data, cleaning, model).
    """
    path = CACHE_DIR / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    result = compute()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(result))
    return result
