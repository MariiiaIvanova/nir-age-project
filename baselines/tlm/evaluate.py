"""Evaluate TitaNet + TLM using the project's Brouhaha speech-window protocol."""

import argparse
import pickle
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def main():
    native = ROOT / "output/native"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--run", type=Path, default=native / "baseline_runs/tlm_brouhaha_v2")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.seconds = 4
    args.seed = 42
    args.vad_cache = native / "vad_brouhaha/speech.sqlite"
    splits = native / "validation_seed42"
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers non-negative")

    python = ROOT.parent / "tlm_venv/bin/python"
    titanet = ROOT / "weights/titanet_large.nemo"
    tree = ROOT / "weights/tlm_age_mixup_3.pkl"
    sys.path.insert(0, str(ROOT / "app"))
    import torch

    from benchmark import TESTS
    from evaluation import evaluate
    from runtime import write_json

    required = [python, titanet, tree]
    if not args.smoke:
        required += [args.vad_cache, *(splits / f"{corpus}_test.txt" for corpus in TESTS)]
        if args.run.exists():
            parser.error(f"Run directory already exists: {args.run}. Choose a new --run.")
    for path in required:
        if not path.is_file():
            parser.error(f"Required file is missing: {path}")

    device = args.device
    args.device = "cpu"
    with subprocess.Popen(
        [str(python), "-Bu", "-m", "baselines.tlm.worker", str(titanet), str(tree), device],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    ) as worker:
        def receive():
            try:
                return pickle.load(worker.stdout)
            except EOFError as error:
                raise RuntimeError(f"TLM worker exited with code {worker.wait()}") from error

        class WindowScorer(torch.nn.Module):
            def forward(self, windows):
                audio = windows.contiguous().numpy().tobytes()
                pickle.dump((tuple(windows.shape), audio), worker.stdin)
                worker.stdin.flush()
                return torch.tensor(receive(), dtype=torch.float32)

        try:
            receive()
            model = WindowScorer().eval()
            if args.smoke:
                generator = torch.Generator().manual_seed(args.seed)
                windows = torch.randn(2, 64000, generator=generator) * 0.1
                with torch.inference_mode():
                    batch = model(windows)
                    individual = torch.cat([model(window.unsqueeze(0)) for window in windows])
                torch.testing.assert_close(batch, individual, rtol=1e-4, atol=1e-3)
                if not torch.isfinite(batch).all():
                    raise ValueError("Nonfinite TLM prediction")
                print(f"TLM ages in years: {batch.tolist()}")
                return

            args.run.mkdir(parents=True)
            write_json(args.run / "config.json", {
                "baseline": "tlm",
                "checkpoint": str(tree),
                "titanet_checkpoint": str(titanet),
                "routing": "hard",
                "protocol": "speech_windows_v2",
                "splits": str(splits),
                "vad_cache": str(args.vad_cache),
                "seconds": args.seconds,
                "seed": args.seed,
                "device": device,
                "batch_size": args.batch_size,
                "workers": args.workers,
            })
            evaluate(model, splits, args.run, args)
        finally:
            try:
                worker.stdin.close()
            except BrokenPipeError:
                pass


if __name__ == "__main__":
    main()
