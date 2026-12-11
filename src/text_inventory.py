"""Детерминированный список уникальных текстов для E5."""

import json
import time

import polars as pl

from src.semantic_contract import (
    EMBED_ROOT, PIPELINE_ID, SPEC, load_inventory, mapping_sha256, source_sha256,
)

start = time.perf_counter()
EMBED_ROOT.mkdir(parents=True, exist_ok=True)
manifest_path = EMBED_ROOT / "text_inventory.json"
if manifest_path.exists():
    load_inventory()
    print(f"Список текстов проверен: {PIPELINE_ID}")
else:
    if any(EMBED_ROOT.glob("*_texts.parquet")):
        raise ValueError("Неполный список текстов без манифеста; старый кэш использовать нельзя")
    sources = [
        pl.scan_parquet(f"cache/lexical/{name}/part-*.parquet")
        for name in ("static", "static_test")
    ]
    manifest = {
        "pipeline_id": PIPELINE_ID,
        "spec": SPEC,
        "source_sha256": source_sha256(),
        "embedding_dim": 384,
    }
    for role, column in (("query", "query_norm"), ("passage", "title_norm")):
        destination = EMBED_ROOT / f"{role}_texts.parquet"
        texts = (
            pl.concat([part.select(pl.col(column).fill_null("").alias("text"))
                       for part in sources])
            .unique()
            .sort("text")
            .collect(engine="streaming")
            .with_row_index("text_id")
        )
        texts.write_parquet(destination, compression="zstd")
        digest, count = mapping_sha256(destination)
        manifest[role] = {
            "unique": count,
            "empty": int(texts["text"].eq("").sum()),
            "parquet_bytes": destination.stat().st_size,
            "mapping_sha256": digest,
        }
    manifest["expected_float16_cache_bytes"] = sum(
        manifest[role]["unique"] for role in ("query", "passage")
    ) * 384 * 2
    manifest["inventory_seconds"] = round(time.perf_counter() - start, 2)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Уникальные тексты сохранены в порядке UTF-8: {PIPELINE_ID}")
