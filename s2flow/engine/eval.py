import json
from logging import getLogger
from time import perf_counter

import pandas as pd
import rasterio as rio
import torch
import torchmetrics.functional as TMF
from tqdm import tqdm

from ..data.datasets import get_test_dataloader
from ..data.transforms import prepare_sr_batch
from ..metrics import MultispectralDISTS, MultispectralLPIPS
from .sampling import get_sampler

logger = getLogger(__name__)


@torch.no_grad()
def sr_model_evaluation(config, model, dataloader=None):
    """Evaluate full sampling on the ordered DOP20 test split."""
    loader = get_test_dataloader(config) if not dataloader else dataloader
    if not len(loader.dataset):
        logger.warning("Empty DOP20 test split, skipping final evaluation.")
        return {}

    model.eval()
    device = next(model.parameters()).device
    sampler = get_sampler(config, model)
    lpips = MultispectralLPIPS(config)
    dists = MultispectralDISTS(config)
    out_path = config.paths.out_path
    save_images = config.get("eval", {}).get("save_eval_samples", False)
    image_dir = out_path / "sr_outputs"
    if save_images:
        image_dir.mkdir(parents=True, exist_ok=True)

    paths = iter(loader.dataset.dataset_1.image_paths)
    start = perf_counter()
    sampling_time = 0.0
    rows = []
    for lr, hr in tqdm(loader, desc="DOP20 test"):
        cond, target = prepare_sr_batch(lr.to(device), hr.to(device))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        tick = perf_counter()
        pred = sampler.sample(cond).float().clamp(-1, 1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        sampling_time += perf_counter() - tick

        options = dict(data_range=(-1, 1), reduction="none")
        scores = {
            "L1": (pred - target).abs().mean(dim=(1, 2, 3)),
            "PSNR": TMF.image.peak_signal_noise_ratio(pred, target, dim=(1, 2, 3), **options),
            "SSIM": TMF.image.structural_similarity_index_measure(pred, target, **options),
            "MS-SSIM": TMF.image.multiscale_structural_similarity_index_measure(pred, target, **options),
            "LPIPS": lpips(pred, target),
            "DISTS": dists(pred, target),
        }
        for i in range(len(pred)):
            path = next(paths)
            row = {key: values.reshape(-1)[i].item() for key, values in scores.items()}
            rows.append({"sample_id": path.stem, **row})
            if save_images:
                with rio.open(path) as src:
                    profile = src.profile.copy()
                    height, width = pred.shape[-2:]
                    transform = src.transform * rio.Affine.scale(src.width / width, src.height / height)
                profile.update(dtype="float32", count=pred.shape[1], nodata=None,
                               width=width, height=height, transform=transform)
                with rio.open(image_dir / path.name, "w", **profile) as dst:
                    dst.write(((pred[i] + 1) / 2).cpu().numpy())

    results = pd.DataFrame(rows).set_index("sample_id")
    results.to_csv(out_path / "sr_evaluation_metrics.csv")
    results.describe().T.to_csv(out_path / "sr_evaluation_summary_stats.csv", index_label="metric")
    times = {"total_time_seconds": perf_counter() - start, "sampling_time_seconds": sampling_time}
    (out_path / "sr_evaluation_times.json").write_text(json.dumps(times, indent=4))
    logger.info("DOP20 test metrics: %s", results.mean().to_dict())
    return results.mean().to_dict()
