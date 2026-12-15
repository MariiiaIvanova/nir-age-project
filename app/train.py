import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from audio_data import AgeDataset, FullEpochBatches
from benchmark import LISTS
from extractors import EXTRACTOR_DEPTHS
from model import AgeRegressor
from model_v2 import AgeRegressorV2
from evaluation import validate, evaluate
from runtime import RunTimer, write_json


def loss_value(pred, target, kind):
    if kind == "mse":
        return (pred - target).square().mean()
    p = pred - pred.mean()
    t = target - target.mean()
    denom = p.square().mean() + t.square().mean() + (pred.mean() - target.mean()).square()
    return 1 - 2 * (p * t).mean() / denom.clamp_min(1e-8)


def make_optimizer(model, args):
    if args.encoder_lr is None:
        # Preserve parameter order and the single group used by old checkpoints.
        parameters = model.parameters()
    else:
        encoder = list(model.encoder.parameters())
        encoder_ids = {id(p) for p in encoder}
        head = [p for p in model.parameters() if id(p) not in encoder_ids]
        parameters = [dict(params=head, lr=args.lr),
                      dict(params=encoder, lr=args.encoder_lr)]
    return torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)


def make_scheduler(optimizer, args, steps_per_epoch):
    if not args.warmup_epochs:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    warmup = args.warmup_epochs * steps_per_epoch
    total = args.epochs * steps_per_epoch

    def scale(step):
        # Scheduler sets the LR for the next update. First update is nonzero.
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1., (step - warmup) / (total - warmup))
        return .5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)


def training_signature(args):
    signature = {k: v for k, v in vars(args).items()
                 if k not in ("weights", "splits", "run", "resume", "smoke", "vad_cache")}
    # Omit opt-in settings at their defaults to preserve old resume signatures.
    for key, default in (("encoder_lr", None), ("grad_clip", None), ("warmup_epochs", 0), ("parallel_encoder", False), ("architecture", "v1")):
        if signature.get(key) == default:
            signature.pop(key, None)
    layers = signature.pop("layers", None)
    if layers is not None and layers != EXTRACTOR_DEPTHS.get(args.extractor):
        # Keep the existing key for OmniASR checkpoints that used --omniasr-layers.
        key = "omniasr_layers" if args.extractor == "omniasr_w2v_300m" else "layers"
        signature[key] = layers
    return signature


def update(model, optimizer, batch, device, loss_name, grad_clip=None, diagnostics=None):
    wave, target = (v.to(device) for v in batch)
    optimizer.zero_grad(set_to_none=True)
    pred = model(wave)
    loss = loss_value(pred, target, loss_name)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip if grad_clip is not None else float("inf"), error_if_nonfinite=True)
    optimizer.step()
    if diagnostics is not None:
        detached = pred.detach().double()
        diagnostics['sum'] += detached.sum().item()
        diagnostics['squares'] += detached.square().sum().item()
        diagnostics['grad_sum'] += norm.item()
        diagnostics['grad_max'] = max(diagnostics['grad_max'], norm.item())
        diagnostics['steps'] += 1
        diagnostics['clipped_steps'] += int(grad_clip is not None and norm.item() > grad_clip)
    return loss.item(), norm.item()


def main(args, timer):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check NVIDIA Container Toolkit and GPU_ID.")
    if args.parallel_encoder and (args.device != "cuda" or torch.cuda.device_count() != 2):
        raise SystemExit("--parallel-encoder requires exactly two visible CUDA devices.")
    if not args.weights.is_file():
        raise SystemExit(f"Missing {args.weights}. Provide the local checkpoint for --extractor; download it with tools/download_weights.py.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    splits = args.splits.resolve(strict=True)
    audit = json.loads((splits / "audit.json").read_text())
    hashes = {n: hashlib.sha256((splits / f"{n}.txt").read_bytes()).hexdigest() for n in LISTS}
    if hashes != audit["prepared_sha256"]:
        raise ValueError("Prepared lists differ from the audit")
    partition = json.loads((splits / "partition.json").read_text())
    if partition["source_sha256"] != hashes:
        raise ValueError("Partition does not match prepared benchmark")
    partition_hashes = {n: hashlib.sha256((splits / f"{n}.txt").read_bytes()).hexdigest()
                        for n in ("train", "timit_val", "nnces_val", "agevoxceleb_val")}
    if partition_hashes != partition["files_sha256"]:
        raise ValueError("Train/validation files changed")
    vad_signature = None
    if args.vad_cache:
        manifest = json.loads(args.vad_cache.with_name('manifest.json').read_text())
        if not manifest.get('complete'):
            raise ValueError('VAD is incomplete')
        expected = dict(partition_hashes)
        expected.update({k: v for k,v in hashes.items() if k != 'all_train'})
        if manifest['config']['split_hashes'] != expected:
            raise ValueError('VAD belongs to different splits')
        from vad import file_sha256
        if file_sha256(args.vad_cache) != manifest['cache_sha256']:
            raise ValueError('VAD cache has changed')
        vad_signature = manifest
    dataset = AgeDataset(splits / "train.txt", training=True, seconds=args.seconds, vad_cache=args.vad_cache)
    if len(dataset) < 2:
        raise ValueError('Insufficient training speech')
    if args.vad_cache:
        print(f'VAD train: {len(dataset)} usable recordings; {len(dataset.excluded)} no_speech', flush=True)
    if args.architecture == "v3":
        from model_v3 import AgeRegressorV3

        model = AgeRegressorV3(
            args.extractor, args.weights, parallel_encoder=args.parallel_encoder,
            layers=args.layers,
        )
    elif args.architecture == "v2":
        model = AgeRegressorV2(args.extractor, args.weights, parallel_encoder=args.parallel_encoder)
    else:
        train_mean = sum(r[-1] for r in dataset.rows) / len(dataset)
        model = AgeRegressor(args.extractor, args.weights, train_mean,
                             parallel_encoder=args.parallel_encoder)
    model = model.to(args.device)
    optimizer = make_optimizer(model, args)
    batches = FullEpochBatches(len(dataset), args.batch_size)
    scheduler = make_scheduler(optimizer, args, len(batches))
    if args.smoke:
        i = next(i for i,r in enumerate(dataset.rows) if r[-1] != dataset.rows[0][-1])
        batch = torch.utils.data.default_collate([dataset[0], dataset[i]])
        loss, norm = update(model, optimizer, batch, args.device, args.loss, args.grad_clip)
        if norm == 0:
            raise ValueError("Zero gradient")
        model.eval()
        with torch.no_grad():
            print("loss", loss, "gradient_norm", norm, "predictions", model(batch[0].to(args.device)).tolist())
        print("Smoke optimizer: AdamW; partition hashes verified", flush=True)
        return

    run = args.run
    ckpt = run / "last.pt"
    signature = training_signature(args)
    signature.update(protocol="speaker_validation_v1", selection="validation_macro_mae", partition_sha256=partition_hashes, optimizer="adamw", splits_sha256=hashes, weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest())
    if vad_signature:
        signature.update(protocol='speech_windows_v2', vad=vad_signature,
                         short_audio='repeat', evaluation='nonoverlapping_speech_windows_duration_weighted')
    history = []
    best_score = float("inf")
    best_epoch = None
    if args.resume:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["config"] != signature:
            raise ValueError("Resume configuration or input files changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["random"])
        torch.set_rng_state(state["torch_rng"])
        if args.parallel_encoder:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        elif args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        history = state["history"]
        best_score = state["best_score"]
        best_epoch = state["best_epoch"]
        best_weights = state["best_model"]
        del state
    else:
        run.mkdir(parents=True, exist_ok=False)
        write_json(run / "config.json", signature)
        if args.vad_cache:
            write_json(run / 'train_no_speech.json', [dict(corpus=c,speaker=sp,path=p,age=a) for c,sp,p,a in dataset.excluded])
    timer.active = True
    timer.save()
    print(f"Training: {len(dataset)} records; AdamW; {args.epochs} epochs; validation each epoch", flush=True)
    print(f"Optimization: head_lr={args.lr}; encoder_lr={args.encoder_lr if args.encoder_lr is not None else args.lr}; "
          f"warmup_epochs={args.warmup_epochs}; grad_clip={args.grad_clip}", flush=True)
    if args.parallel_encoder:
        print("Encoder training uses two visible GPUs; validation and test use the first.", flush=True)
    loader = DataLoader(dataset, batch_sampler=batches,
                        num_workers=args.workers)
    for epoch in range(len(history) + 1, args.epochs + 1):
        model.train()
        total = count = 0
        diagnostics = dict(sum=0., squares=0., grad_sum=0., grad_max=0., steps=0, clipped_steps=0)
        lr_start = [group['lr'] for group in optimizer.param_groups]
        with timer.stage("train", epoch=epoch):
            for batch in loader:
                lr_last = [g["lr"] for g in optimizer.param_groups]
                value, _ = update(model, optimizer, batch, args.device, args.loss,
                                  args.grad_clip, diagnostics)
                if args.warmup_epochs:
                    scheduler.step()
                n = len(batch[1])
                total += value * n
                count += n
        print(f"Epoch {epoch}: train loss={total/count:.6f}; validating...", flush=True)
        with timer.stage("validation", epoch=epoch):
            val = validate(model, splits, args)
        history.append(dict(epoch=epoch, loss=total/count, lr=lr_last[0], n=count,
                            validation=val,
                            lr_start=lr_start, lr_next=[g['lr'] for g in optimizer.param_groups],
                            gradient_norm_mean=diagnostics['grad_sum']/diagnostics['steps'],
                            gradient_norm_max=diagnostics['grad_max'],
                            clipped_steps=diagnostics['clipped_steps'],
                            prediction_mean=diagnostics['sum']/count,
                            prediction_std=math.sqrt(max(0., diagnostics['squares']/count - (diagnostics['sum']/count)**2))))
        if val["macro_mae"] < best_score:
            best_score, best_epoch = val["macro_mae"], epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_tmp = run / "best.tmp"
            torch.save(dict(config=signature, model=best_weights, epoch=best_epoch,
                            validation_macro_mae=best_score), best_tmp)
            best_tmp.replace(run / "best.pt")
        if not args.warmup_epochs:
            scheduler.step()
        history[-1]["lr_next"] = [g["lr"] for g in optimizer.param_groups]
        cuda_rng = None
        if args.parallel_encoder:
            cuda_rng = torch.cuda.get_rng_state_all()
        elif args.device == "cuda":
            cuda_rng = torch.cuda.get_rng_state()
        tmp = ckpt.with_suffix(".tmp")
        torch.save(dict(config=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), history=history, best_score=best_score,
                        best_epoch=best_epoch, best_model=best_weights, random=random.getstate(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=cuda_rng), tmp)
        tmp.replace(ckpt)
        write_json(run / "history.json", history)
        print(history[-1], flush=True)
    write_json(run / "history.json", history)
    # last.pt also contains best weights, making resume robust to interrupted writes.
    model.load_state_dict(best_weights)
    torch.save(dict(config=signature, model=best_weights, epoch=best_epoch,
                    validation_macro_mae=best_score), run / "best.tmp")
    (run / "best.tmp").replace(run / "best.pt")
    write_json(run / "selection.json", dict(epoch=best_epoch, validation_macro_mae=best_score))
    print(f"Testing best epoch {best_epoch} (validation macro MAE={best_score:.4f})", flush=True)
    with timer.stage("test"):
        evaluate(model, splits, run, args)
    print("Training and all five tests completed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--architecture", choices=["v1", "v2", "v3"], default="v1")
    p.add_argument("--extractor", default="whisper_tiny")
    p.add_argument("--layers", "--omniasr-layers", type=int, metavar="N",
                   help="Keep the first N blocks of a supported v3 extractor (currently OmniASR; default: all)")
    p.add_argument("--splits", type=Path, default=Path("/output/validation_seed42"))
    p.add_argument("--weights", type=Path, default=Path("/weights/tiny.pt"))
    p.add_argument("--run", type=Path, default=Path("/output/runs/whisper_tiny_ccc"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--loss", choices=["ccc", "mse"], default="ccc")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seconds", type=float, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--encoder-lr", type=float, default=None, help="Optional separate LR for pretrained extractor; --lr then applies to regression network")
    p.add_argument("--grad-clip", type=float, default=None, help="Optional global gradient norm limit; disabled by default")
    p.add_argument("--warmup-epochs", type=int, default=0, help="Linear per-update warmup, then per-update cosine; 0 preserves epoch cosine")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--vad-cache", type=Path, help="Completed Brouhaha speech.sqlite; enables speech-only train and full-recording evaluation")
    p.add_argument("--parallel-encoder", action="store_true",
                   help="Split the encoder across exactly two visible GPUs during training")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.layers is not None:
        max_layers = EXTRACTOR_DEPTHS.get(args.extractor)
        if args.architecture != "v3" or max_layers is None:
            p.error("--layers requires v3 and an extractor that supports depth selection")
        if not 1 <= args.layers <= max_layers:
            p.error(f"--layers must be between 1 and {max_layers} for {args.extractor}")
    if not (0.1 <= args.seconds <= 30 and args.epochs > 0 and args.batch_size >= 2 and args.workers >= 0):
        p.error("Invalid duration, epoch count, batch size or worker count")
    if (not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or any(v is not None and (not math.isfinite(v) or v <= 0)
                   for v in (args.encoder_lr, args.grad_clip))
            or not 0 <= args.warmup_epochs < args.epochs):
        p.error("LR and clipping must be positive and finite; 0 <= warmup epochs < epochs")
    with RunTimer(args.run, args.device, enabled=not args.smoke) as timer:
        main(args, timer)
