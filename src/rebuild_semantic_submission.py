"""Повторно обучить только E6.2 и собрать ансамбль с готовым LightGBM."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool

from src.lexical_features import FOLD_COLUMNS, STATIC_COLUMNS
from src.packer import align_predictions, pack_submission
from src.semantic_contract import (
    EMBED_ROOT, MODEL_REVISION, PIPELINE_ID, SEMANTIC_ROOT, file_sha256,
    load_embedding_manifest, load_inventory,
)

CONFIGS = Path("configs")
CACHE = Path("cache")
DATA = Path("data")
cfg_d = json.loads((CONFIGS / "D_tuned.json").read_text(encoding="utf-8"))
cfg_cb = json.loads((CONFIGS / "E6.2.json").read_text(encoding="utf-8"))
FEATURES = cfg_cb["features"]
SEMANTIC = FEATURES[-9:]
if (len(FEATURES) != 118 or len(cfg_d["features"]) != 109 or
        FEATURES[:109] != cfg_d["features"] or cfg_cb["params"]["iterations"] != 180):
    raise ValueError("Финальная конфигурация E6.2 не совпадает с проверенной")


def verify_semantic_cache():
    inventory = load_inventory()
    embeddings = load_embedding_manifest(inventory)
    semantic = json.loads((SEMANTIC_ROOT / "manifest.json").read_text(encoding="utf-8"))
    if (semantic.get("pipeline_id") != PIPELINE_ID or
            semantic.get("embedding_manifest_sha256") !=
            file_sha256(EMBED_ROOT / "embedding_manifest.json") or
            semantic.get("features") != SEMANTIC or
            semantic.get("model_revision") != MODEL_REVISION or
            embeddings["mapping_sha256"] != semantic.get("mapping_sha256")):
        raise ValueError("Семантические признаки относятся к другому E5-кэшу")


def read_parts(folder, columns):
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(folder)
    return pd.concat(
        [pd.read_parquet(part, columns=columns) for part in parts], ignore_index=True
    )


def load_frame(split):
    keys = ["search_id", "item_id", "day"] + (["target"] if split == "train" else [])
    basic = [name for name in cfg_d["features"]
             if name not in STATIC_COLUMNS and name not in FOLD_COLUMNS]
    frame = read_parts(CACHE / "tabular" / split, keys + basic)
    sources = [
        (CACHE / "lexical" / ("static" if split == "train" else "static_test"),
         STATIC_COLUMNS),
        (CACHE / "tfidf/final" / split, FOLD_COLUMNS),
        (SEMANTIC_ROOT / split, SEMANTIC),
    ]
    for folder, columns in sources:
        extra = read_parts(folder, ["search_id", "item_id", "day"] + columns)
        if len(frame) != len(extra):
            raise ValueError(f"Длина частей не совпадает: {folder}")
        for key in ("search_id", "item_id", "day"):
            if not np.array_equal(frame[key].to_numpy(), extra[key].to_numpy()):
                raise ValueError(f"Порядок {key} не совпадает: {folder}")
        frame = pd.concat([frame, extra[columns]], axis=1)
    return frame


def train(output):
    model_path = output / "E6.2.cbm"
    prediction_path = output / "E6.2_predictions.parquet"
    if model_path.exists() or prediction_path.exists():
        raise FileExistsError("Модель или прогнозы уже существуют; задайте другой --output-dir")
    verify_semantic_cache()
    frame = load_frame("train")
    if set(frame.day.unique()) != {0, 1, 2, 3, 4}:
        raise ValueError("Неполный диапазон тренировочных дней")
    frame = frame.sort_values("search_id", kind="stable").reset_index(drop=True)
    keep = frame.groupby("search_id", sort=False).target.transform("max").gt(0)
    eligible = frame.loc[keep].reset_index(drop=True)
    sizes = eligible.groupby("search_id", sort=False).size().to_numpy()
    if (sizes.sum() != len(eligible) or
            eligible.search_id.ne(eligible.search_id.shift()).fillna(True).sum() != len(sizes)):
        raise ValueError("Границы групп search_id нарушены")
    if len(eligible) != 1_052_596 or len(sizes) != 31_292:
        raise ValueError("Количество положительных выдач отличается от финальной конфигурации")
    pool = Pool(
        eligible[FEATURES], eligible.target.to_numpy(np.float32),
        group_id=eligible.search_id.to_numpy(),
    )
    del frame, eligible
    gc.collect()
    model = CatBoostRanker(**cfg_cb["params"])
    model.fit(pool)
    del pool
    gc.collect()
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))
    test = load_frame("test")
    scores = np.asarray(model.predict(test[FEATURES]), dtype=np.float64)
    if len(scores) != len(test) or not np.isfinite(scores).all():
        raise ValueError("Недопустимые прогнозы E6.2")
    prediction = test[["search_id", "item_id"]].copy()
    prediction["score"] = scores
    prediction.to_parquet(prediction_path, index=False, compression="zstd")
    (output / "E6.2_metadata.json").write_text(json.dumps({
        "pipeline_id": PIPELINE_ID,
        "model_revision": MODEL_REVISION,
        "features": FEATURES,
        "params": cfg_cb["params"],
        "train_rows": 1_052_596,
        "train_groups": 31_292,
        "test_rows": len(test),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"E6.2: 180 итераций, {len(test):,} прогнозов; {PIPELINE_ID}")


def aligned_scores(sample, path):
    prediction = pd.read_parquet(path)
    if (list(prediction.columns) != ["search_id", "item_id", "score"] or
            prediction.duplicated(["search_id", "item_id"]).any()):
        raise ValueError(f"Недопустимая структура прогнозов: {path}")
    aligned = sample[["search_id", "item_id"]].merge(
        prediction, on=["search_id", "item_id"], how="left",
        sort=False, validate="one_to_one",
    )
    scores = aligned.score.to_numpy(np.float64)
    if len(aligned) != len(sample) or not np.isfinite(scores).all():
        raise ValueError(f"Неполные прогнозы: {path}")
    return scores


def submit(output, lightgbm_prediction):
    csv_path = output / "submission.csv"
    packed_path = output / "submission-top10.txt"
    if csv_path.exists() or packed_path.exists():
        raise FileExistsError("Контрольный submission уже существует")
    verify_semantic_cache()
    sample = pd.read_csv(
        DATA / "sample_submission.csv",
        dtype={"search_id": "string", "item_id": "string"},
    )
    if (list(sample.columns) != ["search_id", "item_id", "score"] or
            sample.duplicated(["search_id", "item_id"]).any()):
        raise ValueError("Неверная структура sample_submission.csv")
    first = aligned_scores(sample, lightgbm_prediction)
    second = aligned_scores(sample, output / "E6.2_predictions.parquet")
    group = sample.search_id
    rank_first = pd.Series(first).groupby(group, sort=False).rank(
        method="average", pct=True).to_numpy()
    rank_second = pd.Series(second).groupby(group, sort=False).rank(
        method="average", pct=True).to_numpy()
    blended = (0.5 * rank_first + 0.5 * rank_second).astype(np.float64)
    if not np.isfinite(blended).all():
        raise ValueError("Ансамбль содержит неконечные оценки")
    result = sample[["search_id", "item_id"]].copy()
    result["score"] = blended
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(csv_path, index=False, float_format="%.17g")
    test_keys = pd.read_csv(
        DATA / "test.csv.gz", usecols=["search_id", "item_id"],
        dtype={"search_id": "string", "item_id": "string"},
    )
    packed = pack_submission(align_predictions(test_keys, result))
    packed_path.write_text(packed, encoding="ascii")
    print(f"Контрольный submission: {len(result):,} строк; {PIPELINE_ID}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["train", "submit"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/deterministic_e5"))
    parser.add_argument("--lightgbm-pred", type=Path,
                        default=Path("outputs/D_tuned_predictions.parquet"))
    args = parser.parse_args()
    if args.phase == "train":
        train(args.output_dir)
    else:
        submit(args.output_dir, args.lightgbm_pred)


if __name__ == "__main__":
    main()
