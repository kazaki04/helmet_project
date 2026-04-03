from pathlib import Path
import os
import random

import numpy as np
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "dataset.yaml"
RUNS_DIR = ROOT / "runs" / "detect" / "helmet_detection"
PHASE1_EPOCHS = 70
PHASE2_EPOCHS = 30


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def pick_base_weights(vram_gb: float) -> str:
    if 0 < vram_gb <= 4.5:
        # Prioritize the lightest model on 4GB GPUs to maximize speed per epoch.
        candidates = [ROOT / "yolov8n.pt", ROOT / "yolov8s.pt", ROOT / "yolov8m.pt"]
    else:
        candidates = [ROOT / "yolov8x.pt", ROOT / "yolov8l.pt", ROOT / "yolov8m.pt"]

    for weight_path in candidates:
        if weight_path.exists():
            return str(weight_path)

    return "yolov8n.pt" if 0 < vram_gb <= 4.5 else "yolov8x.pt"


def build_hardware_profile() -> dict:
    vram_gb = 0.0
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    low_mem_win = os.name == "nt" and 0 < vram_gb <= 4.5

    if low_mem_win:
        return {
            "vram_gb": vram_gb,
            "device": 0,
            "workers": 0,
            "cache": "ram",
            "amp": True,
            "imgsz_phase1": 416,
            "batch_phase1": 16,
            "imgsz_phase2": 640,
            "batch_phase2": 8,
            "imgsz_eval": 640,
            "batch_eval": 4,
        }

    return {
        "vram_gb": vram_gb,
        "device": 0 if torch.cuda.is_available() else "cpu",
        "workers": 8,
        "cache": "ram",
        "amp": True,
        "imgsz_phase1": 640,
        "batch_phase1": -1,
        "imgsz_phase2": 768,
        "batch_phase2": -1,
        "imgsz_eval": 768,
        "batch_eval": 8,
    }


def on_fit_epoch_end(trainer) -> None:
    epoch = trainer.epoch + 1
    metrics = trainer.metrics or {}

    if not metrics:
        print(f"Epoch {epoch:03d} | Validation metrics: N/A (val=False for this phase)")
        return

    precision = metrics.get("metrics/precision(B)")
    recall = metrics.get("metrics/recall(B)")
    map50 = metrics.get("metrics/mAP50(B)")
    map5095 = metrics.get("metrics/mAP50-95(B)")

    if None in (precision, recall, map50, map5095):
        print(f"Epoch {epoch:03d} | Validation metrics not ready yet")
        return

    print(
        f"Epoch {epoch:03d} | "
        f"P: {precision:.4f} | R: {recall:.4f} | "
        f"mAP50: {map50:.4f} | mAP50-95: {map5095:.4f}"
    )


def main() -> None:
    seed_everything(42)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    profile = build_hardware_profile()
    device = profile["device"]
    base_weights = "yolov8n.pt"

    print(
        "Hardware profile | "
        f"VRAM: {profile['vram_gb']:.1f} GB | "
        f"workers: {profile['workers']} | cache: {profile['cache']} | amp: {profile['amp']}"
    )

    print("Starting Phase 1 training (strong augment + long schedule)...")
    model = YOLO(base_weights)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    phase1 = model.train(
        data=str(DATA_YAML),
        epochs=PHASE1_EPOCHS,
        imgsz=profile["imgsz_phase1"],
        batch=profile["batch_phase1"],
        device=device,
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        cos_lr=True,
        close_mosaic=10,
        patience=25,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.10,
        scale=0.50,
        shear=2.0,
        perspective=0.0005,
        fliplr=0.50,
        flipud=0.0,
        mosaic=0.5,
        mixup=0.0,
        copy_paste=0.0,
        amp=profile["amp"],
        cache=profile["cache"],
        workers=profile["workers"],
        val=False,
        seed=42,
        deterministic=False,
        project=str(RUNS_DIR),
        name="yolov8_highacc_phase1",
        exist_ok=True,
        pretrained=True,
        save=True,
        save_period=-1,
        plots=False,
        verbose=True,
    )

    phase1_best = Path(phase1.save_dir) / "weights" / "best.pt"
    if not phase1_best.exists():
        raise FileNotFoundError(f"Cannot find phase-1 best weights at {phase1_best}")

    print("Starting Phase 2 fine-tuning (higher resolution, lower augmentation)...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    finetune_model = YOLO(str(phase1_best))
    finetune_model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    phase2 = finetune_model.train(
        data=str(DATA_YAML),
        epochs=PHASE2_EPOCHS,
        imgsz=profile["imgsz_phase2"],
        batch=profile["batch_phase2"],
        device=device,
        optimizer="SGD",
        lr0=0.003,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=2.0,
        cos_lr=True,
        patience=12,
        close_mosaic=0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        amp=profile["amp"],
        cache=profile["cache"],
        workers=profile["workers"],
        seed=42,
        deterministic=False,
        project=str(RUNS_DIR),
        name="yolov8_highacc_phase2",
        exist_ok=True,
        pretrained=True,
        save=True,
        save_period=-1,
        plots=False,
        verbose=True,
    )

    phase2_best = Path(phase2.save_dir) / "weights" / "best.pt"
    best_for_eval = phase2_best if phase2_best.exists() else phase1_best

    print("Evaluating on test split with TTA enabled...")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    best_model = YOLO(str(best_for_eval))
    metrics = best_model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=profile["imgsz_eval"],
        batch=profile["batch_eval"],
        device=device,
        conf=0.001,
        iou=0.7,
        augment=True,
        plots=True,
        project=str(RUNS_DIR),
        name="yolov8_highacc_test_eval",
        exist_ok=True,
    )

    print("-" * 70)
    print(f"Training complete. Best model: {best_for_eval}")
    print(f"Test mAP50-95: {metrics.box.map:.4f}")
    print(f"Test mAP50: {metrics.box.map50:.4f}")
    print("-" * 70)


if __name__ == "__main__":
    main()