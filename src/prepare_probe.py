"""Локальная выборка текстов для проверки скорости; тексты не покидают компьютер."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.semantic_contract import EMBED_ROOT, PIPELINE_ID, load_inventory

inventory = load_inventory()
rng = np.random.default_rng(2027)
root = EMBED_ROOT
payload = {
    "pipeline_id": PIPELINE_ID,
    "mapping_sha256": {
        role: inventory[role]["mapping_sha256"] for role in ("query", "passage")
    },
}
for role, size in (("query", 512), ("passage", 4096)):
    values = pd.read_parquet(root / f"{role}_texts.parquet", columns=["text"])["text"]
    values = values.loc[values.ne("")].reset_index(drop=True)
    positions = rng.choice(len(values), size=min(size, len(values)), replace=False)
    payload[role] = values.iloc[positions].tolist()
(root / "probe_texts.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
print({role: len(payload[role]) for role in payload})
