"""Девять скалярных признаков E5 для фактических пар запроса и заголовка."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.semantic_contract import (
    EMBED_ROOT, PIPELINE_ID, SEMANTIC_ROOT, file_sha256,
    load_embedding_manifest, load_inventory,
)

CACHE = EMBED_ROOT
FEATURES = ["s6_cosine", "s6_rank", "s6_rank_pct", "s6_minus_mean",
            "s6_minus_median", "s6_gap_to_max", "s6_search_std",
            "s6_rank_gap_pctr", "s6_rank_gap_lexical"]
inventory = load_inventory()
manifest = load_embedding_manifest(inventory)
if manifest["embedding_dim"] != 384:
    raise ValueError("Embedding dimension mismatch")
SEMANTIC_ROOT.mkdir(parents=True, exist_ok=True)
source_path = SEMANTIC_ROOT / "source.json"
source_record = {
    "pipeline_id": PIPELINE_ID,
    "embedding_manifest_sha256": file_sha256(CACHE / "embedding_manifest.json"),
    "mapping_sha256": manifest["mapping_sha256"],
}
if source_path.exists():
    if json.loads(source_path.read_text(encoding="utf-8")) != source_record:
        raise ValueError("Семантические признаки относятся к другому кэшу эмбеддингов")
else:
    if any(SEMANTIC_ROOT.glob("*/part-*.parquet")):
        raise ValueError("Семантические части существуют без подтверждённого источника")
    source_path.write_text(json.dumps(source_record, indent=2), encoding="utf-8")
q_lookup = pd.read_parquet(CACHE / "query_texts.parquet").set_index("text")["text_id"]
t_lookup = pd.read_parquet(CACHE / "passage_texts.parquet").set_index("text")["text_id"]
q_emb = np.memmap(CACHE / "query_embeddings.f16", dtype=np.float16, mode="r",
                  shape=(inventory["query"]["unique"], 384))
t_emb = np.memmap(CACHE / "passage_embeddings.f16", dtype=np.float16, mode="r",
                  shape=(inventory["passage"]["unique"], 384))


def build_part(split: str, part: Path) -> int:
    destination = SEMANTIC_ROOT / split / part.name
    if destination.exists():
        return len(pd.read_parquet(destination, columns=["day"]))
    source = pd.read_parquet(part, columns=["search_id", "item_id", "day",
                                                 "query_norm", "title_norm",
                                                 "d_fuzzy_ratio_rank_pct"])
    basic = pd.read_parquet(Path("cache/tabular") / split / part.name,
                            columns=["search_id", "item_id", "day", "pctr_rank_pct"])
    if not np.array_equal(source[["search_id", "item_id", "day"]].to_numpy(),
                          basic[["search_id", "item_id", "day"]].to_numpy()):
        raise ValueError(f"Static/base alignment mismatch: {split}/{part.name}")
    q_ids = source.query_norm.fillna("").map(q_lookup)
    t_ids = source.title_norm.fillna("").map(t_lookup)
    if q_ids.isna().any() or t_ids.isna().any():
        raise ValueError(f"Text missing from embedding inventory: {split}/{part.name}")
    q_ids = q_ids.to_numpy(np.int32)
    t_ids = t_ids.to_numpy(np.int32)
    score = np.empty(len(source), dtype=np.float32)
    for offset in range(0, len(source), 50_000):
        stop = min(offset+50_000, len(source))
        queries = np.asarray(q_emb[q_ids[offset:stop]], dtype=np.float32)
        titles = np.asarray(t_emb[t_ids[offset:stop]], dtype=np.float32)
        score[offset:stop] = np.einsum("ij,ij->i", queries, titles, optimize=True)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite cosine score")
    result = source[["search_id", "item_id", "day"]].copy()
    result["s6_cosine"] = score
    group = result.groupby("search_id", sort=False, observed=True).s6_cosine
    rank = group.rank(method="min", ascending=False).astype(np.float32)
    size = group.transform("size").to_numpy(np.float32)
    pct = ((rank.to_numpy() - 1) / np.maximum(size - 1, 1)).astype(np.float32)
    result["s6_rank"] = rank
    result["s6_rank_pct"] = pct
    result["s6_minus_mean"] = (score - group.transform("mean").to_numpy()).astype(np.float32)
    result["s6_minus_median"] = (score - group.transform("median").to_numpy()).astype(np.float32)
    result["s6_gap_to_max"] = (group.transform("max").to_numpy() - score).astype(np.float32)
    result["s6_search_std"] = group.transform("std").fillna(0).to_numpy(np.float32)
    result["s6_rank_gap_pctr"] = pct - np.nan_to_num(
        basic.pctr_rank_pct.to_numpy(np.float32), nan=0.0)
    result["s6_rank_gap_lexical"] = pct - np.nan_to_num(
        source.d_fuzzy_ratio_rank_pct.to_numpy(np.float32), nan=0.0)
    if not np.isfinite(result[FEATURES].to_numpy()).all():
        raise ValueError("Nonfinite semantic feature")
    destination.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(destination, index=False, compression="zstd")
    return len(result)


started = time.perf_counter()
totals = {}
for split, folder in (("train", "static"), ("test", "static_test")):
    total = 0
    for part in sorted((Path("cache/lexical") / folder).glob("part-*.parquet")):
        total += build_part(split, part)
    totals[split] = total
    print(f"{split}: {total:,} aligned semantic rows", flush=True)
(SEMANTIC_ROOT / "manifest.json").write_text(json.dumps({
    "rows": totals, "features": FEATURES, "model_revision": manifest["revision"],
    "time_seconds": round(time.perf_counter()-started, 2),
    "source": "normalized E5 static query/title; full aligned candidate pairs",
    **source_record,
}, indent=2), encoding="utf-8")
