"""Сравнить два независимых прогона нового семантического конвейера."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.semantic_contract import DIM, PIPELINE_ID, file_sha256, require_contract

FEATURES = ["s6_cosine", "s6_rank", "s6_rank_pct", "s6_minus_mean",
            "s6_minus_median", "s6_gap_to_max", "s6_search_std",
            "s6_rank_gap_pctr", "s6_rank_gap_lexical"]


def manifests(base):
    root = base / "embeddings" / PIPELINE_ID
    inventory = json.loads((root / "text_inventory.json").read_text(encoding="utf-8"))
    embeddings = json.loads((root / "embedding_manifest.json").read_text(encoding="utf-8"))
    semantic = json.loads(
        (base / "semantic" / PIPELINE_ID / "manifest.json").read_text(encoding="utf-8")
    )
    require_contract(inventory, "text_inventory")
    require_contract(embeddings, "embeddings")
    if semantic.get("pipeline_id") != PIPELINE_ID:
        raise ValueError(f"Другой семантический конвейер: {base}")
    for role in ("query", "passage"):
        expected = inventory[role]["unique"] * DIM * 2
        array = root / f"{role}_embeddings.f16"
        if (array.stat().st_size != expected or
                file_sha256(array) != embeddings["roles"][role]["sha256"] or
                inventory[role]["mapping_sha256"] !=
                embeddings["mapping_sha256"][role]):
            raise ValueError(f"Неверный кэш {role}: {base}")
    return inventory, embeddings, semantic


def compare_semantic(first, second):
    total = 0
    equal = np.zeros(len(FEATURES), dtype=np.int64)
    for split in ("train", "test"):
        left = sorted((first / "semantic" / PIPELINE_ID / split).glob("part-*.parquet"))
        right = sorted((second / "semantic" / PIPELINE_ID / split).glob("part-*.parquet"))
        if not left or [p.name for p in left] != [p.name for p in right]:
            raise ValueError(f"Набор частей отличается: {split}")
        for a_path, b_path in zip(left, right):
            a = pd.read_parquet(a_path, columns=["search_id", "item_id"] + FEATURES)
            b = pd.read_parquet(b_path, columns=["search_id", "item_id"] + FEATURES)
            if (len(a) != len(b) or
                    not np.array_equal(a[["search_id", "item_id"]].to_numpy(),
                                       b[["search_id", "item_id"]].to_numpy())):
                raise ValueError(f"Ключи не совпадают: {split}/{a_path.name}")
            x = a[FEATURES].to_numpy()
            y = b[FEATURES].to_numpy()
            equal += np.count_nonzero(x == y, axis=0)
            total += len(a)
    return total, equal


def compare_predictions(first_output, second_output):
    first = pd.read_parquet(first_output / "E6.2_predictions.parquet")
    second = pd.read_parquet(second_output / "E6.2_predictions.parquet")
    if (len(first) != len(second) or
            not np.array_equal(first[["search_id", "item_id"]].to_numpy(),
                               second[["search_id", "item_id"]].to_numpy())):
        raise ValueError("Ключи прогнозов CatBoost различаются")
    identical = np.array_equal(first.score.to_numpy(), second.score.to_numpy())
    packed_equal = (
        file_sha256(first_output / "submission-top10.txt") ==
        file_sha256(second_output / "submission-top10.txt")
    )
    return len(first), identical, packed_equal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-cache-base", type=Path, required=True)
    parser.add_argument("--second-cache-base", type=Path, required=True)
    parser.add_argument("--first-output", type=Path, required=True)
    parser.add_argument("--second-output", type=Path, required=True)
    args = parser.parse_args()
    a, ea, _ = manifests(args.first_cache_base)
    b, eb, _ = manifests(args.second_cache_base)
    mapping_equal = all(
        a[role]["mapping_sha256"] == b[role]["mapping_sha256"]
        for role in ("query", "passage")
    )
    embeddings_equal = all(
        ea["roles"][role]["sha256"] == eb["roles"][role]["sha256"]
        for role in ("query", "passage")
    )
    rows, equal = compare_semantic(args.first_cache_base, args.second_cache_base)
    pred_rows, predictions_equal, packed_equal = compare_predictions(
        args.first_output, args.second_output
    )
    print(f"Порядок text_id совпадает: {mapping_equal}")
    print(f"Байты эмбеддингов совпадают: {embeddings_equal}")
    print(f"Семантические признаки: {rows:,} строк; "
          f"доли точного совпадения: {dict(zip(FEATURES, (equal / rows).round(8)))}")
    print(f"CatBoost: {pred_rows:,} прогнозов; точное совпадение: {predictions_equal}")
    print(f"Упакованные top-10 совпадают: {packed_equal}")
    if not (mapping_equal and embeddings_equal and np.all(equal == rows) and
            predictions_equal and packed_equal):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
