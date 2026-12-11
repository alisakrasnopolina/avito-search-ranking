"""Загрузка весов и токенизатора E5 с зафиксированной ревизией."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download

from src.semantic_contract import (
    EMBED_ROOT, MODEL_REPO, MODEL_REVISION, PIPELINE_ID, file_sha256,
)

OUT = EMBED_ROOT / "model"
marker = OUT / "revision.json"
if marker.exists():
    manifest = json.loads(marker.read_text(encoding="utf-8"))
    if (manifest.get("repo") != MODEL_REPO or
            manifest.get("revision") != MODEL_REVISION or
            manifest.get("pipeline_id") != PIPELINE_ID):
        raise ValueError("Весовые файлы модели относятся к другому конвейеру")
    for name, digest in manifest["sha256"].items():
        if file_sha256(OUT / name) != digest:
            raise ValueError(f"Изменён файл модели: {name}")
else:
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError("Каталог модели существует без проверенного revision.json")
    snapshot_download(
        repo_id=MODEL_REPO, revision=MODEL_REVISION, local_dir=OUT,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json"],
    )
    names = ["config.json", "model.safetensors", "tokenizer.json",
             "tokenizer_config.json", "special_tokens_map.json"]
    manifest = {
        "repo": MODEL_REPO,
        "revision": MODEL_REVISION,
        "pipeline_id": PIPELINE_ID,
        "sha256": {name: file_sha256(OUT / name) for name in names},
    }
    marker.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(f"Проверена ревизия E5: {MODEL_REVISION}", flush=True)
