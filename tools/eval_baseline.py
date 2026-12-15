"""Evaluate pretrained baselines with the project's Brouhaha speech-window protocol."""

import argparse
import sys
from contextlib import closing, nullcontext
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "output" / "native"
sys.path[:0] = [str(ROOT / "app"), str(ROOT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", choices=("vox_profile", "speaker_profiling"), default="vox_profile")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Check inference without reading corpora")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--speaker-python", type=Path, default=ROOT.parent / "speaker-profiling_venv/bin/python")
    parser.add_argument("--speaker-checkpoint", type=Path, default=ROOT / "weights/speaker_profiling.ckpt")
    args = parser.parse_args()
    if args.run is None:
        args.run = NATIVE / "baseline_runs" / f"{args.baseline}_brouhaha_v2"
    args.seconds = 4
    args.seed = 42
    args.vad_cache = NATIVE / "vad_brouhaha" / "speech.sqlite"
    splits = NATIVE / "validation_seed42"
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers non-negative")

    from benchmark import TESTS

    if not args.smoke:
        for path in (args.vad_cache, *(splits / f"{corpus}_test.txt" for corpus in TESTS)):
            if not path.is_file():
                parser.error(f"Required file is missing: {path}")
        if args.run.exists():
            parser.error(f"Run directory already exists: {args.run}. Choose a new --run.")

    if args.baseline == "speaker_profiling":
        from baselines.speaker_profiling.client import SpeakerProfilingClient

        checkpoint = args.speaker_checkpoint.resolve()
        # Preserve the venv executable path rather than dereferencing its symlink.
        python = args.speaker_python.absolute()
        for path in (python, checkpoint):
            if not path.is_file():
                parser.error(f"Required file is missing: {path}")
        model_context = closing(SpeakerProfilingClient(python, checkpoint, args.device, ROOT))
        # The evaluator prepares CPU windows. Only the worker uses the selected GPU.
        evaluation_device = "cpu"
        checkpoint = str(checkpoint)
    else:
        from baselines.vox_profile.adapter import CHECKPOINT, VoxProfile

        checkpoint = CHECKPOINT
        model_context = nullcontext(VoxProfile().to(args.device))
        evaluation_device = args.device

    with model_context as model:
        run_evaluation(model.eval(), args, splits, checkpoint, evaluation_device)


def run_evaluation(model, args, splits, checkpoint, evaluation_device):
    import torch

    from evaluation import evaluate
    from runtime import write_json
    if args.smoke:
        generator = torch.Generator().manual_seed(args.seed)
        windows = (torch.randn(2, 64000, generator=generator) * 0.1).to(evaluation_device)
        with torch.inference_mode():
            batch = model(windows)
            individual = torch.cat([model(window.unsqueeze(0)) for window in windows])
        torch.testing.assert_close(batch, individual, rtol=1e-4, atol=1e-3)
        if not torch.isfinite(batch).all():
            raise ValueError(f"Nonfinite {args.baseline} prediction")
        name = "Vox-Profile" if args.baseline == "vox_profile" else "SpeakerProfiling"
        print(f"{name} ages in years: {batch.tolist()}")
        return

    args.run.mkdir(parents=True)
    write_json(args.run / "config.json", {
        "baseline": args.baseline,
        "checkpoint": checkpoint,
        "protocol": "speech_windows_v2",
        "splits": str(splits),
        "vad_cache": str(args.vad_cache),
        "seconds": args.seconds,
        "seed": args.seed,
        "device": args.device,
        "batch_size": args.batch_size,
        "workers": args.workers,
    })
    args.device = evaluation_device
    evaluate(model, splits, args.run, args)


if __name__ == "__main__":
    main()
