"""Расширенные лексические признаки с IDF для каждого временного среза.

Статические признаки используют только пару запрос/заголовок и выдачу.
TF-IDF обучается на днях до валидации. Разреженные матрицы обрабатываются
частями и не преобразуются целиком в плотный формат.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import snowballstemmer
from rapidfuzz import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.base_features import complete_chunks

SEED = 2027
BASE = Path("cache/lexical")
TFIDF_BASE = Path("cache/tfidf")
TOKENS = re.compile(r"\w+", re.UNICODE)
CYRILLIC = re.compile(r"[а-я]", re.IGNORECASE)
STEMMER = snowballstemmer.stemmer("russian")
STATIC_COLUMNS = [
    "d_stem_overlap", "d_stem_recall", "d_bigram_overlap",
    "d_bigram_recall", "d_char4_jaccard", "d_first_word_match",
    "d_salient_word_recall", "d_fuzzy_ratio", "d_fuzzy_partial",
    "d_fuzzy_token_set", "d_number_recall", "d_model_recall",
    "d_article_recall", "d_normalized_query_chars", "d_normalized_title_chars",
    "d_stem_recall_rank_pct", "d_bigram_recall_rank_pct",
    "d_fuzzy_ratio_rank_pct", "d_char4_jaccard_rank_pct",
    "d_model_recall_rank_pct",
]
FOLD_COLUMNS = ["d_word_tfidf_cosine", "d_char_tfidf_cosine", "d_bm25",
                "d_idf_token_recall", "d_word_tfidf_rank_pct",
                "d_char_tfidf_rank_pct", "d_bm25_rank_pct"]


@lru_cache(maxsize=400_000)
def normalize(value: str) -> str:
    text = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    return " ".join(TOKENS.findall(text))


@lru_cache(maxsize=500_000)
def stem(token: str) -> str:
    return STEMMER.stemWord(token) if CYRILLIC.search(token) else token


def grams(text: str, width: int = 4) -> set[str]:
    return {text[i:i + width] for i in range(max(0, len(text) - width + 1))}


def text_row(query: str, title: str) -> tuple[float, ...]:
    qw = query.split()
    tw = title.split()
    qs = {stem(word) for word in qw}
    ts = {stem(word) for word in tw}
    qb = set(zip(qw, qw[1:]))
    tb = set(zip(tw, tw[1:]))
    qg, tg = grams(query), grams(title)
    qnums = {word for word in qw if word.isdigit()}
    tnums = {word for word in tw if word.isdigit()}
    qmodels = {word for word in qw if len(word) >= 3 and any(c.isdigit() for c in word)
               and any(c.isalpha() for c in word)}
    tmodels = {word for word in tw if len(word) >= 3 and any(c.isdigit() for c in word)
               and any(c.isalpha() for c in word)}
    qarticles = {word for word in qw if len(word) >= 5 and
                 (any(c.isdigit() for c in word) or word.isascii())}
    tarticles = {word for word in tw if len(word) >= 5 and
                 (any(c.isdigit() for c in word) or word.isascii())}
    salient = sorted((word for word in set(qw) if len(word) >= 3),
                     key=lambda word: (-len(word), word))[:2]
    return (
        len(qs & ts), len(qs & ts) / len(qs) if qs else 0,
        len(qb & tb), len(qb & tb) / len(qb) if qb else 0,
        len(qg & tg) / len(qg | tg) if qg or tg else 0,
        float(bool(qw) and stem(qw[0]) in ts),
        sum(word in tw for word in salient) / len(salient) if salient else 0,
        fuzz.ratio(query, title) / 100, fuzz.partial_ratio(query, title) / 100 if query and title else 0,
        fuzz.token_set_ratio(query, title) / 100 if query and title else 0,
        len(qnums & tnums) / len(qnums) if qnums else 0,
        len(qmodels & tmodels) / len(qmodels) if qmodels else 0,
        len(qarticles & tarticles) / len(qarticles) if qarticles else 0,
        len(query), len(title),
    )


def static_features(frame: pd.DataFrame) -> pd.DataFrame:
    q = frame["query"].fillna("").astype(str).map(normalize)
    t = frame["title"].fillna("").astype(str).map(normalize)
    data = np.fromiter((value for query, title in zip(q, t)
                        for value in text_row(query, title)),
                       dtype=np.float32, count=len(frame) * 15).reshape(len(frame), 15)
    result = pd.DataFrame(data, columns=STATIC_COLUMNS[:15])
    result.insert(0, "title_norm", t.to_numpy())
    result.insert(0, "query_norm", q.to_numpy())
    result.insert(0, "day", frame["day"].to_numpy(dtype=np.int8))
    result.insert(0, "item_id", frame["item_id"].to_numpy())
    result.insert(0, "search_id", frame["search_id"].to_numpy())
    group = result.groupby("search_id", sort=False)
    size = group["item_id"].transform("size")
    for col in ("d_stem_recall", "d_bigram_recall", "d_fuzzy_ratio",
                "d_char4_jaccard", "d_model_recall"):
        rank = group[col].rank(method="min", ascending=False)
        result[col + "_rank_pct"] = ((rank - 1) / (size - 1).clip(lower=1)).astype(np.float32)
    return result


def build_static(raw_path: Path, chunk_size: int = 100_000):
    target_dir = BASE / "static"
    target_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    paths = []
    total = 0
    for i, frame in enumerate(complete_chunks(raw_path, chunk_size)):
        path = target_dir / f"part-{i:04d}.parquet"
        if not path.exists():
            feature = static_features(frame)
            feature.to_parquet(path, index=False, compression="zstd")
        else:
            feature = pd.read_parquet(path, columns=["search_id"])
        paths.append(path.name)
        total += len(feature)
        print(f"static D part {i:04d}: {len(feature):,}, total {total:,}", flush=True)
    manifest = {"seed": SEED, "parts": paths, "rows": total,
                "static_columns": STATIC_COLUMNS, "fold_columns": FOLD_COLUMNS,
                "seconds": round(time.perf_counter() - started, 2)}
    (BASE / "static_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def training_sample(parts: list[Path], train_end: int, max_titles: int = 120_000):
    titles = []
    query_set = set()
    for part in parts:
        frame = pd.read_parquet(part, columns=["day", "query_norm", "title_norm"])
        frame = frame.loc[frame.day.le(train_end)]
        if frame.empty:
            continue
        query_set.update(frame.query_norm.unique())
        if len(titles) < max_titles:
            # Детерминированная подвыборка не включает заголовки валидации.
            sampled = frame.title_norm.iloc[::max(1, len(frame) // 5000)].drop_duplicates()
            titles.extend(sampled.iloc[:max_titles - len(titles)].tolist())
    return titles + sorted(query_set)


def word_idf_features(query: list[str], title: list[str], vocabulary: dict,
                      idf: np.ndarray, avgdl: float):
    n = len(query)
    bm25 = np.zeros(n, dtype=np.float32)
    recall = np.zeros(n, dtype=np.float32)
    for i, (q, t) in enumerate(zip(query, title)):
        qtokens = set(q.split())
        ttokens = t.split()
        tf = Counter(ttokens)
        dl = len(ttokens)
        numerator = 0.0
        denominator = 0.0
        score = 0.0
        for token in qtokens:
            index = vocabulary.get(token)
            weight = float(idf[index]) if index is not None else 0.0
            denominator += weight
            if token in tf:
                numerator += weight
                count = tf[token]
                score += weight * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * dl / avgdl))
        bm25[i] = score
        recall[i] = numerator / denominator if denominator else 0.0
    return bm25, recall


def fold_features(frame: pd.DataFrame, word: TfidfVectorizer,
                  char: TfidfVectorizer, avgdl: float, batch_size: int = 20_000):
    result = frame[["search_id", "item_id", "day"]].copy()
    n = len(frame)
    values = np.empty((n, 4), dtype=np.float32)
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        query = frame.query_norm.iloc[start:stop].tolist()
        title = frame.title_norm.iloc[start:stop].tolist()
        qw, tw = word.transform(query), word.transform(title)
        qc, tc = char.transform(query), char.transform(title)
        values[start:stop, 0] = np.asarray(qw.multiply(tw).sum(axis=1)).ravel()
        values[start:stop, 1] = np.asarray(qc.multiply(tc).sum(axis=1)).ravel()
        values[start:stop, 2], values[start:stop, 3] = word_idf_features(
            query, title, word.vocabulary_, word.idf_, avgdl)
        del qw, tw, qc, tc
    for i, col in enumerate(FOLD_COLUMNS[:4]):
        result[col] = values[:, i]
    group = result.groupby("search_id", sort=False)
    size = group["item_id"].transform("size")
    for col in ("d_word_tfidf_cosine", "d_char_tfidf_cosine", "d_bm25"):
        rank = group[col].rank(method="min", ascending=False)
        result[col.replace("_cosine", "") + "_rank_pct"] = (
            (rank - 1) / (size - 1).clip(lower=1)).astype(np.float32)
    return result


def build_fold(valid_day: int, train_end_override: int | None = None):
    train_end = valid_day - 1 if train_end_override is None else train_end_override
    target_dir = TFIDF_BASE / (f"fold{valid_day}" if train_end_override is None else
                         f"fold{train_end}to{valid_day}")
    target_dir.mkdir(parents=True, exist_ok=True)
    parts = sorted((BASE / "static").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError("Build static D first")
    started = time.perf_counter()
    corpus = training_sample(parts, train_end)
    print(f"fold {valid_day}: train-only TF-IDF fit corpus={len(corpus):,}", flush=True)
    word = TfidfVectorizer(ngram_range=(1, 2), max_features=30_000,
                           min_df=2, dtype=np.float32, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                           max_features=25_000, min_df=3, dtype=np.float32,
                           sublinear_tf=True)
    word.fit(corpus)
    char.fit(corpus)
    avgdl = max(1.0, sum(len(text.split()) for text in corpus) / len(corpus))
    fit_seconds = time.perf_counter() - started
    print(f"fold {valid_day}: word vocab={len(word.vocabulary_):,}, "
          f"char vocab={len(char.vocabulary_):,}, fit={fit_seconds:.1f}s", flush=True)
    total = 0
    for i, part in enumerate(parts):
        destination = target_dir / part.name
        if destination.exists():
            total += len(pd.read_parquet(destination, columns=["day"]))
            continue
        frame = pd.read_parquet(part)
        active = frame.day.le(train_end) | frame.day.eq(valid_day)
        if active.all():
            transformed = fold_features(frame, word, char, avgdl)
        else:
            transformed = frame[["search_id", "item_id", "day"]].copy()
            for col in FOLD_COLUMNS:
                transformed[col] = np.full(len(frame), np.nan, dtype=np.float32)
            if active.any():
                scored = fold_features(frame.loc[active], word, char, avgdl)
                transformed.loc[active, FOLD_COLUMNS] = scored[FOLD_COLUMNS].to_numpy()
        transformed.to_parquet(destination, index=False, compression="zstd")
        total += len(transformed)
        print(f"fold {valid_day} D part {i:04d}: {len(transformed):,}, total {total:,}", flush=True)
    manifest = {"train_days": [0, train_end], "valid_day": valid_day,
                "fit_corpus": len(corpus), "word_vocab": len(word.vocabulary_),
                "char_vocab": len(char.vocabulary_), "fit_seconds": round(fit_seconds, 2),
                "total_seconds": round(time.perf_counter() - started, 2),
                "features": FOLD_COLUMNS, "rows": total, "seed": SEED}
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def probe_content(raw_path: Path):
    frame = pd.read_csv(raw_path, compression="gzip", usecols=["query", "title"],
                        nrows=100_000).fillna("")
    query = frame["query"].astype(str)
    title = frame["title"].astype(str)
    result = {"sample_rows": len(frame), "unique_queries": query.nunique(),
              "unique_titles": title.nunique(),
              "query_mean_chars": round(query.str.len().mean(), 2),
              "title_mean_chars": round(title.str.len().mean(), 2),
              "query_cyrillic_share": round(query.map(lambda s: any(
                  "а" <= c.lower() <= "я" or c.lower() == "ё" for c in s)).mean(), 5),
              "query_digit_share": round(query.map(lambda s: any(c.isdigit() for c in s)).mean(), 5),
              "query_yo_share": round(query.map(lambda s: "ё" in s.lower()).mean(), 5),
              "query_hyphen_share": round(query.map(lambda s: "-" in s).mean(), 5)}
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / "text_probe.json").write_text(json.dumps(result, indent=2,
        ensure_ascii=False), encoding="utf-8")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--fold", type=int, choices=[2, 3, 4])
    parser.add_argument("--train-end", type=int, help="Override training cutoff, e.g. 0 for 0->4 stress")
    parser.add_argument("--train", type=Path, default=Path("data/train.csv.gz"))
    args = parser.parse_args()
    if args.probe:
        probe_content(args.train)
    elif args.static:
        build_static(args.train)
    elif args.fold:
        build_fold(args.fold, args.train_end)
    else:
        parser.error("Specify --static or --fold")


if __name__ == "__main__":
    main()
