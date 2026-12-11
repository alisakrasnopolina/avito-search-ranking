"""Локальные эмбеддинги E5 в float16 для уникальных запросов и заголовков."""

import json
import time

import numpy as np
import pyarrow.parquet as pq

from src.semantic_contract import (
    BATCH_SIZE, DIM, EMBED_ROOT, MAX_LENGTH, MODEL_REVISION, PIPELINE_ID, SPEC,
    configure_torch, file_sha256, load_embedding_manifest, load_inventory,
    require_contract,
)

torch = configure_torch()
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = EMBED_ROOT
CACHE = ROOT
MODEL = ROOT / "model"
inventory = load_inventory()
benchmark = json.loads((CACHE / "benchmark.json").read_text(encoding="utf-8"))
require_contract(benchmark, "benchmark")
mapping = {role: inventory[role]["mapping_sha256"] for role in ("query", "passage")}
if benchmark.get("mapping_sha256") != mapping or benchmark.get("selected_batch_size") != BATCH_SIZE:
    raise ValueError("Benchmark рассчитан для другого списка текстов или размера батча")
if not benchmark.get("gate_passed"):
    raise RuntimeError("Mass inference forbidden by benchmark gate")
revision = json.loads((MODEL / "revision.json").read_text(encoding="utf-8"))
if revision.get("revision") != MODEL_REVISION or revision.get("pipeline_id") != PIPELINE_ID:
    raise ValueError("Веса E5 относятся к другой ревизии")
manifest_path = CACHE / "embedding_manifest.json"
if manifest_path.exists():
    load_embedding_manifest(inventory)
    print(f"Кэш эмбеддингов проверен: {PIPELINE_ID}")
    raise SystemExit(0)
batch_size = BATCH_SIZE
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
model = AutoModel.from_pretrained(MODEL, local_files_only=True,
                                  use_safetensors=True).to("cuda").eval()


def encode(texts: list[str], role: str) -> np.ndarray:
    result = np.zeros((len(texts), DIM), dtype=np.float16)
    active = [i for i, text in enumerate(texts) if text]
    if not active:
        return result
    batches = [active[i:i+batch_size] for i in range(0, len(active), batch_size)]
    with torch.inference_mode():
        for positions in batches:
            prefixed = [f"{role}: {texts[i]}" for i in positions]
            inputs = tokenizer(prefixed, padding=True, truncation=True, max_length=MAX_LENGTH,
                               return_tensors="pt").to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                hidden = model(**inputs).last_hidden_state
                hidden = hidden.masked_fill(~inputs.attention_mask[..., None].bool(), 0)
                pooled = hidden.sum(dim=1) / inputs.attention_mask.sum(dim=1)[..., None]
                vectors = F.normalize(pooled.float(), dim=1)
            if not torch.isfinite(vectors).all():
                raise ValueError(f"Nonfinite {role} vectors")
            result[positions] = vectors.cpu().numpy().astype(np.float16)
    return result


summary = {"model": SPEC["model"], "pipeline_id": PIPELINE_ID, "spec": SPEC,
           "mapping_sha256": mapping, "revision": MODEL_REVISION,
           "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0), "batch_size": batch_size,
           "max_length": MAX_LENGTH, "embedding_dtype": "float16", "embedding_dim": DIM,
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
           "roles": {}}
start_all = time.perf_counter()
for role in ("query", "passage"):
    count = int(inventory[role]["unique"])
    path = CACHE / f"{role}_embeddings.f16"
    checkpoint = CACHE / f"{role}_progress.json"
    progress = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else None
    if progress and (progress.get("pipeline_id") != PIPELINE_ID or
                     progress.get("mapping_sha256") != mapping[role]):
        raise ValueError(f"Контрольная точка {role} относится к другому text_id")
    completed = progress["completed"] if progress else 0
    if completed and not path.exists():
        raise FileNotFoundError(f"Checkpoint exists without cache: {role}")
    if path.exists() and progress is None:
        raise ValueError(f"Кэш {role} существует без контрольной точки")
    matrix = np.memmap(path, dtype=np.float16, mode="r+" if path.exists() else "w+",
                       shape=(count, DIM))
    reader = pq.ParquetFile(CACHE / f"{role}_texts.parquet")
    if reader.metadata.num_rows != count:
        raise ValueError(f"Text inventory mismatch: {role}")
    start = time.perf_counter()
    for batch in reader.iter_batches(batch_size=8192, columns=["text_id", "text"]):
        ids = batch.column("text_id").to_numpy()
        if int(ids[-1]) < completed:
            continue
        if ids[0] != completed or not np.array_equal(ids, np.arange(ids[0], ids[0]+len(ids))):
            raise ValueError(f"Noncontiguous {role} text IDs at {completed}")
        texts = batch.column("text").to_pylist()
        matrix[completed:completed+len(texts)] = encode(texts, role)
        completed += len(texts)
        matrix.flush()
        checkpoint.write_text(json.dumps({"completed": completed, "total": count,
                                          "role": role, "revision": MODEL_REVISION,
                                          "pipeline_id": PIPELINE_ID,
                                          "mapping_sha256": mapping[role]}),
                              encoding="utf-8")
        if completed % 200_000 < 8192 or completed == count:
            print(f"{role}: {completed:,}/{count:,}", flush=True)
    torch.cuda.synchronize()
    del matrix
    summary["roles"][role] = {"texts": count, "seconds": round(time.perf_counter()-start, 2),
                               "cache_bytes": path.stat().st_size,
                               "sha256": file_sha256(path)}
summary["total_seconds"] = round(time.perf_counter()-start_all, 2)
summary["cache_bytes"] = sum(value["cache_bytes"] for value in summary["roles"].values())
(CACHE / "embedding_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({"total_seconds": summary["total_seconds"],
                  "cache_bytes": summary["cache_bytes"]}), flush=True)
