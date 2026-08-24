"""Atomic JSON checkpoint read/write, shared by the news and Twitter runners.

A process killed mid-write (rate limit, Ctrl+C, a broken Twitter session)
must never leave a truncated or corrupt checkpoint file, since both runners
are designed to resume from whatever the checkpoint says on the next run.
"""

import json
import os
from pathlib import Path


def load_checkpoint(path: Path, default: dict) -> dict:
    if not path.exists():
        return dict(default)
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + '.tmp')
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)
