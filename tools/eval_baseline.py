"""Evaluate Vox-Profile with the project's Brouhaha speech-window protocol."""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "output" / "native"
sys.path[:0] = [str(ROOT / "app"), str(ROOT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Check inference without reading corpora")
    parser.add_argument(
        "--run", type=Path, default=NATIVE / "baseline_runs" / "vox_profile_brouhaha_v2"
    )
    args = parser.parse_args()
    args.seconds = 4
    args.seed = 42
    args.vad_cache = NATIVE / "vad_brouhaha" / "speech.sqlite"
    splits = NATIVE / "validation_seed42"
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers non-negative")

    import torch

    from baselines.vox_profile.adapter import CHECKPOINT, VoxProfile
    from benchmark import TESTS
    from evaluation import evaluate
    from runtime import write_json

    if not args.smoke:
        for path in (args.vad_cache, *(splits / f"{corpus}_test.txt" for corpus in TESTS)):
            if not path.is_file():
                parser.error(f"Required file is missing: {path}")
        if args.run.exists():
            parser.error(f"Run directory already exists: {args.run}. Choose a new --run.")

    model = VoxProfile().to(args.device).eval()
    if args.smoke:
        generator = torch.Generator().manual_seed(args.seed)
        windows = (torch.randn(2, 64000, generator=generator) * 0.1).to(args.device)
        with torch.inference_mode():
            batch = model(windows)
            individual = torch.cat([model(window.unsqueeze(0)) for window in windows])
        torch.testing.assert_close(batch, individual, rtol=1e-4, atol=1e-3)
        if not torch.isfinite(batch).all():
            raise ValueError("Nonfinite Vox-Profile prediction")
        print(f"Vox-Profile ages in years: {batch.tolist()}")
        return

    args.run.mkdir(parents=True)
    write_json(args.run / "config.json", {
        "baseline": "vox_profile",
        "checkpoint": CHECKPOINT,
        "protocol": "speech_windows_v2",
        "splits": str(splits),
        "vad_cache": str(args.vad_cache),
        "seconds": args.seconds,
        "seed": args.seed,
        "device": args.device,
        "batch_size": args.batch_size,
        "workers": args.workers,
    })
    evaluate(model, splits, args.run, args)


if __name__ == "__main__":
    main()
