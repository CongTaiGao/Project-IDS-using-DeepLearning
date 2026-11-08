import time
from statistics import median

import numpy as np
import torch


def _sync_device(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def measure_latency_vram(
    model, mau, dev, batches=(1, 256), warmups=5, runs=30
):
    was_training = model.training
    model.eval().to(dev)
    mau = mau.to(dev)
    out = {}
    for batch in batches:
        x = mau.repeat((batch + len(mau) - 1) // len(mau), 1)[:batch]
        for _ in range(warmups):
            model(x)
        _sync_device(dev)
        if torch.device(dev).type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            model(x)
            _sync_device(dev)
            times.append(time.perf_counter() - start)
        med = median(times)
        out[batch] = {
            "ms_batch": med * 1000,
            "ms_request": med * 1000 / batch,
            "requests_s": batch / med,
            "p90_batch_ms": float(np.percentile(times, 90) * 1000),
            "peak_vram_mb": (
                torch.cuda.max_memory_allocated() / 1024**2
                if torch.device(dev).type == "cuda"
                else np.nan
            ),
        }
    model.train(was_training)
    return out
