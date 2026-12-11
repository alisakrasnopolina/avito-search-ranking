"""Потоковая генерация табличных и базовых текстовых признаков.

Каждая часть Parquet содержит целые выдачи search_id. Признаки используют
только кандидатов и предоставленную историю; target копируется как метка.
На этом этапе обучаемых текстовых преобразований нет.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2027
KEYS = ["search_id", "item_id", "day", "target"]
A_COLUMNS = [
    "pctr", "price", "item_age_days", "category", "location_id",
    "user_known", "user_history_present", "user_views_7d",
    "user_item_views_7d", "user_logcat_views_7d",
    "user_item_hours_since_view", "user_logcat_view_share_7d",
    "user_logcat_hours_since_view", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
TEXT_RE = re.compile(r"\w+", re.UNICODE)


def _text(text: object):
    norm = " ".join(str(text).casefold().split()) if pd.notna(text) else ""
    words = TEXT_RE.findall(norm)
    tokens = set(words)
    numbers = {token for token in tokens if token.isdigit()}
    grams = {norm[i:i + 3] for i in range(max(0, len(norm) - 2))}
    return norm, len(words), tokens, numbers, grams


def _text_features(frame: pd.DataFrame) -> pd.DataFrame:
    unique_queries = frame["query"].fillna("").unique()
    query_cache = {query: _text(query) for query in unique_queries}
    values = np.empty((len(frame), 10), dtype=np.float32)
    for i, (query, title) in enumerate(zip(frame["query"].fillna(""),
                                           frame["title"].fillna(""))):
        q, qw, qt, qn, qg = query_cache[query]
        t, tw, tt, tn, tg = _text(title)
        overlap = len(qt & tt)
        union = len(qt | tt)
        gram_union = len(qg | tg)
        values[i] = (
            len(q), len(t), qw, tw, overlap,
            overlap / len(qt) if qt else 0,
            overlap / union if union else 0,
            float(bool(q) and q in t),
            len(qn & tn) / len(qn) if qn else 0,
            len(qg & tg) / gram_union if gram_union else 0,
        )
    columns = ["query_chars", "title_chars", "query_words", "title_words",
               "token_overlap", "query_token_recall", "token_jaccard",
               "query_full_in_title", "numeric_token_recall", "char_trigram_jaccard"]
    result = pd.DataFrame(values, columns=columns, index=frame.index)
    result["query_partial_in_title"] = (result["token_overlap"] > 0).astype("float32")
    return result


def generate_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    frame = raw.reset_index(drop=True).copy()
    if "target" not in frame:
        frame["target"] = -1
    output = frame[KEYS].copy()
    output["day"] = pd.to_numeric(output["day"], errors="raise").astype("int8")
    output["target"] = pd.to_numeric(output["target"], errors="raise").astype("int8")
    for col in A_COLUMNS:
        output[col] = pd.to_numeric(frame[col], errors="coerce").astype("float32")
        output[col] = output[col].replace([np.inf, -np.inf], np.nan)

    b = []
    def add(name: str, values):
        output[name] = np.asarray(values, dtype=np.float32)
        b.append(name)

    log_fields = ["price", "item_age_days", "user_views_7d",
                  "user_item_views_7d", "user_logcat_views_7d",
                  "user_logcat_median_view_price_7d"]
    for col in log_fields:
        add("log1p_" + col, np.log1p(output[col].clip(lower=0)))
    for col in A_COLUMNS:
        add("missing_" + col, output[col].isna())

    grouped = output.groupby("search_id", sort=False, observed=True)
    size = grouped["pctr"].transform("size").astype("float32")
    add("search_size", size)
    for col, ascending in (("pctr", False), ("price", True), ("item_age_days", True)):
        rank = grouped[col].rank(method="min", ascending=ascending)
        add(col + "_rank", rank)
        add(col + "_rank_pct", (rank - 1) / (size - 1).clip(lower=1))
        for statistic in ("mean", "median", "min", "max", "std"):
            stat = grouped[col].transform(statistic).astype("float32")
            add(col + "_search_" + statistic, stat)
            if statistic in ("mean", "median"):
                add(col + "_minus_" + statistic, output[col] - stat)

    add("pctr_gap_to_leader", grouped["pctr"].transform("max") - output["pctr"])
    med_price = output["price_search_median"]
    add("price_over_search_median", output["price"] / med_price.where(med_price > 0))
    add("price_over_user_median", output["price"] /
        output["user_logcat_median_view_price_7d"].where(output["user_logcat_median_view_price_7d"] > 0))
    add("price_minus_user_median", output["price"] - output["user_logcat_median_view_price_7d"])
    loc_freq = output.groupby(["search_id", "location_id"], sort=False,
                              observed=True)["pctr"].transform("size")
    add("location_frequency_in_search", loc_freq)
    add("location_share_in_search", loc_freq / size)

    text_features = _text_features(frame)
    c = list(text_features.columns)
    output = pd.concat([output, text_features], axis=1)
    grouped = output.groupby("search_id", sort=False, observed=True)
    for col in ("query_token_recall", "token_jaccard", "char_trigram_jaccard"):
        rank = grouped[col].rank(method="min", ascending=False)
        name = col + "_rank_pct"
        output[name] = ((rank - 1) / (size - 1).clip(lower=1)).astype("float32")
        c.append(name)

    for col in A_COLUMNS + b + c:
        if output[col].dtype != np.float32:
            output[col] = output[col].astype("float32")
        output[col] = output[col].replace([np.inf, -np.inf], np.nan)
    return output, b, c


def complete_chunks(path: Path, chunk_size: int):
    carry = None
    for frame in pd.read_csv(path, chunksize=chunk_size, compression="gzip",
                             dtype={"search_id": "string", "item_id": "string",
                                    "query": "string", "title": "string"}):
        if carry is not None:
            frame = pd.concat([carry, frame], ignore_index=True)
        last_search = frame["search_id"].iloc[-1]
        carry = frame.loc[frame["search_id"].eq(last_search)].copy()
        frame = frame.loc[frame["search_id"].ne(last_search)].copy()
        if not frame.empty:
            yield frame
    if carry is not None and not carry.empty:
        yield carry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    parser.add_argument("--test", type=Path, default=Path("data/test.csv.gz"))
    parser.add_argument("--out", type=Path, default=Path("cache/tabular"))
    parser.add_argument("--chunk-size", type=int, default=100_000)
    args = parser.parse_args()
    manifest_path = args.out / "manifest.json"
    if manifest_path.exists():
        print(f"Feature cache exists: {manifest_path}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": SEED, "parts": {}, "A": A_COLUMNS, "B": [], "C": [],
                "text_transform": "stateless Unicode token and character overlap; no fitted TF-IDF"}
    for split, path in (("train", args.train), ("test", args.test)):
        target_dir = args.out / split
        target_dir.mkdir(exist_ok=True)
        paths = []
        total = 0
        for part, frame in enumerate(complete_chunks(path, args.chunk_size)):
            transformed, b, c = generate_features(frame)
            if not manifest["B"]:
                manifest["B"], manifest["C"] = b, c
            elif manifest["B"] != b or manifest["C"] != c:
                raise ValueError(f"Feature columns differ at {split} part {part}")
            destination = target_dir / f"part-{part:04d}.parquet"
            transformed.to_parquet(destination, index=False, compression="zstd")
            paths.append(destination.name)
            total += len(transformed)
            print(f"{split} part {part:04d}: {len(transformed):,} rows, total {total:,}", flush=True)
        manifest["parts"][split] = paths
        manifest[split + "_rows"] = total
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"A={len(A_COLUMNS)}, B={len(manifest['B'])}, C={len(manifest['C'])}")


if __name__ == "__main__":
    main()
