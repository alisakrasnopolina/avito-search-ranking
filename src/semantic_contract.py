"""Настройки и контроль соответствия text_id, эмбеддингов и семантических признаков."""

import hashlib
import json
import os
from pathlib import Path

MODEL_INFO = json.loads(Path("configs/e5_revision.json").read_text(encoding="utf-8"))
MODEL_REPO = MODEL_INFO["repo"]
MODEL_REVISION = MODEL_INFO["revision"]
BATCH_SIZE = 256
MAX_LENGTH = 128
DIM = 384
ORDER_RULE = "normalised UTF-8 text ascending; empty string first; v1"
CUBLAS_CONFIG = ":4096:8"
SPEC = {
    "version": 1,
    "model": MODEL_REPO,
    "revision": MODEL_REVISION,
    "text_order": ORDER_RULE,
    "batch_size": BATCH_SIZE,
    "max_length": MAX_LENGTH,
    "pooling": "attention-mask mean in autocast float16; L2 in float32",
    "cache_dtype": "float16",
    "deterministic_algorithms": True,
    "cublas_workspace_config": CUBLAS_CONFIG,
    "tf32": False,
}
PIPELINE_ID = "e5_" + hashlib.sha256(
    json.dumps(SPEC, sort_keys=True, ensure_ascii=False).encode("utf-8")
).hexdigest()[:16]
CACHE_BASE = Path(os.environ.get("AVITO_SEMANTIC_CACHE_BASE", "cache"))
EMBED_ROOT = CACHE_BASE / "embeddings" / PIPELINE_ID
SEMANTIC_ROOT = CACHE_BASE / "semantic" / PIPELINE_ID


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_sha256():
    digest = hashlib.sha256()
    for folder in ("static", "static_test"):
        parts = sorted((Path("cache/lexical") / folder).glob("part-*.parquet"))
        if not parts:
            raise FileNotFoundError(f"Нет лексических признаков: {folder}")
        for part in parts:
            digest.update(f"{folder}/{part.name}\0".encode("utf-8"))
            digest.update(file_sha256(part).encode("ascii"))
    return digest.hexdigest()


def mapping_sha256(path):
    import pyarrow.parquet as pq

    digest = hashlib.sha256()
    previous = None
    expected = 0
    reader = pq.ParquetFile(path)
    for batch in reader.iter_batches(batch_size=8192, columns=["text_id", "text"]):
        ids = batch.column("text_id").to_pylist()
        texts = batch.column("text").to_pylist()
        for text_id, value in zip(ids, texts):
            if text_id != expected or value is None:
                raise ValueError(f"Неверное соответствие text_id в {path}")
            if previous is not None and value <= previous:
                raise ValueError(f"Тексты не отсортированы однозначно: {path}")
            encoded = value.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
            previous = value
            expected += 1
    if expected != reader.metadata.num_rows or previous is None:
        raise ValueError(f"Неполный список текстов: {path}")
    return digest.hexdigest(), expected


def require_contract(manifest, kind):
    if manifest.get("pipeline_id") != PIPELINE_ID or manifest.get("spec") != SPEC:
        raise ValueError(
            f"Кэш {kind} создан с другими настройками. "
            f"Используйте новый каталог {PIPELINE_ID}; старые файлы не смешивайте."
        )


def load_inventory():
    path = EMBED_ROOT / "text_inventory.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require_contract(manifest, "text_inventory")
    if manifest["source_sha256"] != source_sha256():
        raise ValueError("Исходные лексические части изменились; нужен новый кэш текстов")
    for role in ("query", "passage"):
        digest, count = mapping_sha256(EMBED_ROOT / f"{role}_texts.parquet")
        if (digest != manifest[role]["mapping_sha256"] or
                count != manifest[role]["unique"]):
            raise ValueError(f"Изменено соответствие text_id для {role}")
    return manifest


def load_embedding_manifest(inventory):
    path = EMBED_ROOT / "embedding_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    require_contract(manifest, "embeddings")
    if manifest["mapping_sha256"] != {
        role: inventory[role]["mapping_sha256"] for role in ("query", "passage")
    }:
        raise ValueError("Эмбеддинги рассчитаны для другого соответствия text_id")
    for role in ("query", "passage"):
        array = EMBED_ROOT / f"{role}_embeddings.f16"
        if (array.stat().st_size != inventory[role]["unique"] * DIM * 2 or
                file_sha256(array) != manifest["roles"][role]["sha256"]):
            raise ValueError(f"Эмбеддинги {role} не совпадают с манифестом")
    return manifest


def configure_torch():
    current = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if current not in (None, CUBLAS_CONFIG):
        raise ValueError(
            f"CUBLAS_WORKSPACE_CONFIG={current!r}; для этого кэша требуется {CUBLAS_CONFIG}"
        )
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_CONFIG
    import torch

    torch.manual_seed(2027)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch
