from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent / "estados"
BASE.mkdir(exist_ok=True)

def save_state(name, **arrays):
    np.savez(BASE / f"{name}.npz", **arrays)

def load_state(name):
    path = BASE / f"{name}.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=True))
    return None
