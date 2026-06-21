"""
Inference benchmarking utility.

Measures average single-image latency (ms), throughput (FPS), and batch
latency for a ``BrainTumorClassifier`` on a given device.

Design goals:
* GPU warm-up passes to flush CUDA caches before timing.
* Synchronised CUDA timing so GPU-bound latency is not under-reported.
* Returns a plain dict so results compose cleanly with the evaluator metrics.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from models.base import BrainTumorClassifier

logger = logging.getLogger(__name__)

# Number of warm-up batches to run before timing begins
_WARMUP_BATCHES = 5
# Number of timed batches used to compute the average
_TIMED_BATCHES  = 20


@torch.no_grad()
def benchmark_inference(
    model:      BrainTumorClassifier,
    loader:     DataLoader,
    device:     torch.device,
    warmup:     int = _WARMUP_BATCHES,
    timed:      int = _TIMED_BATCHES,
) -> Dict[str, Any]:
    """
    Benchmark inference speed on a DataLoader.

    Parameters
    ----------
    model:
        The model to benchmark (will be set to ``eval()`` mode).
    loader:
        DataLoader to draw batches from.  The benchmark iterates up to
        ``warmup + timed`` batches; if the loader is shorter it wraps around.
    device:
        Target device.
    warmup:
        Number of warm-up batches (timings are discarded).
    timed:
        Number of batches used for the actual measurement.

    Returns
    -------
    dict with keys:
        ``batch_size``    – int
        ``latency_ms``    – average *single-image* latency in milliseconds
        ``batch_latency_ms`` – average *batch* latency in milliseconds
        ``fps``           – throughput in images per second
        ``device``        – device string
    """
    model.to(device).eval()
    is_cuda = device.type == "cuda"

    # Collect enough batches for warmup + timing
    all_batches = []
    data_iter   = iter(loader)
    needed      = warmup + timed

    while len(all_batches) < needed:
        try:
            images, _, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            images, _, _ = next(data_iter)
        all_batches.append(images.to(device, non_blocking=True))

    batch_size = all_batches[0].size(0)

    # ── Warm-up ───────────────────────────────────────────────────────────────
    logger.debug("Benchmarking %s – running %d warm-up batches...", model.model_name, warmup)
    for i in range(warmup):
        _ = model(all_batches[i])
    if is_cuda:
        torch.cuda.synchronize(device)

    # ── Timed passes ─────────────────────────────────────────────────────────
    if is_cuda:
        start_event = torch.cuda.Event(enable_timing=True)
        end_event   = torch.cuda.Event(enable_timing=True)
        start_event.record()  # type: ignore[no-untyped-call]
        for i in range(warmup, warmup + timed):
            _ = model(all_batches[i])
        end_event.record()  # type: ignore[no-untyped-call]
        torch.cuda.synchronize(device)
        total_ms = start_event.elapsed_time(end_event)  # ms
    else:
        t0 = time.perf_counter()
        for i in range(warmup, warmup + timed):
            _ = model(all_batches[i])
        total_ms = (time.perf_counter() - t0) * 1000.0

    total_images    = timed * batch_size
    batch_latency   = total_ms / timed
    image_latency   = total_ms / total_images
    fps             = total_images / (total_ms / 1000.0)

    result = {
        "batch_size":       batch_size,
        "latency_ms":       round(image_latency, 3),
        "batch_latency_ms": round(batch_latency,  3),
        "fps":              round(fps, 1),
        "device":           str(device),
        "timed_batches":    timed,
    }

    logger.info(
        "Benchmark [%-18s] | latency=%.2f ms/img | fps=%.1f | device=%s",
        model.model_name,
        image_latency,
        fps,
        device,
    )
    return result
