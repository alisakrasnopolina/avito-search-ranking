"""Проверка скорости CUDA/E5; массовый инференс не начинается при оценке свыше 30 минут."""

import json
import time

from src.semantic_contract import (
    BATCH_SIZE, EMBED_ROOT, MAX_LENGTH, MODEL_REVISION, PIPELINE_ID, SPEC,
    configure_torch, load_inventory, require_contract,
)

torch = configure_torch()
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = EMBED_ROOT
cache = ROOT
model_path = ROOT / "model"
inventory = load_inventory()
sample = json.loads((cache / "probe_texts.json").read_text(encoding="utf-8"))
mapping = {role: inventory[role]["mapping_sha256"] for role in ("query", "passage")}
if sample.get("pipeline_id") != PIPELINE_ID or sample.get("mapping_sha256") != mapping:
    raise ValueError("Пробная выборка относится к другому списку текстов")
revision = json.loads((model_path / "revision.json").read_text(encoding="utf-8"))
if revision.get("revision") != MODEL_REVISION or revision.get("pipeline_id") != PIPELINE_ID:
    raise ValueError("Ревизия E5 не совпадает с настройками кэша")
marker = cache / "benchmark.json"
if marker.exists():
    previous = json.loads(marker.read_text(encoding="utf-8"))
    require_contract(previous, "benchmark")
    if previous.get("mapping_sha256") != mapping:
        raise ValueError("Benchmark относится к другому соответствию text_id")
    if previous.get("gate_passed") and previous.get("selected_batch_size") == BATCH_SIZE:
        print(f"Проверен сохранённый benchmark: batch_size={BATCH_SIZE}")
        raise SystemExit(0)
results = {"torch": torch.__version__, "cuda_runtime": torch.version.cuda,
           "cuda_available": torch.cuda.is_available(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "compute_capability": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,
           "supported_architectures": torch.cuda.get_arch_list() if torch.cuda.is_available() else [],
           "pipeline_id": PIPELINE_ID, "spec": SPEC,
           "mapping_sha256": mapping,
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}


def store():
    (cache / "benchmark.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                           encoding="utf-8")


try:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = "cuda"
    probe = torch.randn((256, 256), device=device, dtype=torch.float16)
    value = (probe @ probe).mean().item()
    results["cuda_matmul_mean"] = value
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True,
                                      use_safetensors=True).to(device).eval()
    batches = {}
    for batch_size in (BATCH_SIZE,):
        texts = sample["passage"][:2048]
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            for offset in range(0, len(texts), batch_size):
                batch = ["passage: " + text for text in texts[offset:offset+batch_size]]
                tokenized = tokenizer(batch, padding=True, truncation=True, max_length=MAX_LENGTH,
                                      return_tensors="pt").to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    hidden = model(**tokenized).last_hidden_state
                    masked = hidden.masked_fill(~tokenized.attention_mask[..., None].bool(), 0)
                    pooled = masked.sum(dim=1) / tokenized.attention_mask.sum(dim=1)[..., None]
                    vectors = F.normalize(pooled.float(), dim=1)
                if not torch.isfinite(vectors).all():
                    raise ValueError("Nonfinite E5 embedding")
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        batches[str(batch_size)] = {"texts": len(texts), "seconds": round(elapsed, 2),
                                    "texts_per_second": round(len(texts)/elapsed, 1)}
    throughput = batches[str(BATCH_SIZE)]["texts_per_second"]
    total = inventory["query"]["unique"] + inventory["passage"]["unique"] - 2
    estimate = total / throughput * 1.15
    results.update({"batches": batches, "selected_batch_size": BATCH_SIZE,
                    "estimated_embedding_seconds_with_15pct_overhead": round(estimate),
                    "estimated_embedding_minutes": round(estimate/60, 2),
                    "max_gpu_reserved_bytes": torch.cuda.max_memory_reserved(0),
                    "gate_passed": estimate <= 1800})
except Exception as error:
    results["error"] = f"{type(error).__name__}: {error}"
    results["gate_passed"] = False
finally:
    store()
print(json.dumps({key: value for key, value in results.items()
                  if key not in ("supported_architectures", "batches")},
                 ensure_ascii=False, indent=2), flush=True)
