"""Validation metrics calculated per corpus; equal corpus weight for selection."""
import csv
import math
from collections import defaultdict
from benchmark import TESTS
from runtime import write_json
import torch
from torch.utils.data import DataLoader
from audio_data import AgeDataset, SpeechWindowDataset

CORPORA = ('timit', 'nnces', 'agevoxceleb')


@torch.inference_mode()
def window_predictions(model, dataset, args):
    sums = torch.zeros(len(dataset), dtype=torch.float64)
    weights = torch.zeros(len(dataset), dtype=torch.float64)
    counts = torch.zeros(len(dataset), dtype=torch.int64)
    loader = DataLoader(SpeechWindowDataset(dataset), batch_size=args.batch_size,
                        num_workers=args.workers,
                        generator=torch.Generator().manual_seed(args.seed))
    for wave, original_samples, index in loader:
        pred = model(wave.to(args.device)).cpu().double()
        if not torch.isfinite(pred).all():
            raise ValueError('Nonfinite window prediction')
        sums.index_add_(0, index, pred * original_samples)
        weights.index_add_(0, index, original_samples.double())
        counts.index_add_(0, index, torch.ones_like(index))
    return [(s/w if w else None, int(n), w/16000)
            for s,w,n in zip(sums.tolist(),weights.tolist(),counts.tolist())]


@torch.inference_mode()
def validate(model, splits, args):
    model.eval()
    metrics = {}
    for corpus in CORPORA:
        ds = AgeDataset(splits / f'{corpus}_val.txt', seconds=args.seconds, vad_cache=getattr(args, 'vad_cache', None))
        predictions, targets = [], []
        if ds.cache:
            for row, (pred, _, _) in zip(ds.rows, window_predictions(model, ds, args)):
                if pred is not None:
                    predictions.append(pred)
                    targets.append(row[-1])
        else:
            loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers,
                                generator=torch.Generator().manual_seed(args.seed))
            for wave, age in loader:
                predictions.extend(model(wave.to(args.device)).cpu().tolist())
                targets.extend(age.tolist())
        p, t = torch.tensor(predictions, dtype=torch.float64), torch.tensor(targets, dtype=torch.float64)
        if not len(t) or not torch.isfinite(p).all():
            raise ValueError(f'Invalid validation predictions: {corpus}')
        delta = p - t
        denominator = p.var(unbiased=False) + t.var(unbiased=False) + (p.mean()-t.mean()).square()
        ccc = 2*((p-p.mean())*(t-t.mean())).mean()/denominator.clamp_min(1e-8)
        metrics[corpus] = dict(n=len(t), mae=delta.abs().mean().item(),
                              rmse=math.sqrt(delta.square().mean().item()),
                              bias=delta.mean().item(), ccc=ccc.item(),
                              prediction_std=p.std(unbiased=False).item())
        if ds.cache:
            metrics[corpus].update(n_total=len(ds), n_no_speech=len(ds)-len(t), coverage=len(t)/len(ds))
    return dict(macro_mae=sum(m['mae'] for m in metrics.values())/len(metrics), corpora=metrics)


@torch.inference_mode()
def evaluate(model, splits, run, args):
    model.eval()
    metrics = {}
    for corpus in TESTS:
        print(f"Testing {corpus}...", flush=True)
        dataset = AgeDataset(splits / f"{corpus}_test.txt", seconds=args.seconds, vad_cache=getattr(args, 'vad_cache', None))
        if dataset.cache:
            predictions = window_predictions(model, dataset, args)
            total = squared = signed = 0.
            speakers = defaultdict(list)
            count = 0
            tmp = run / f"{corpus}.csv.tmp"
            with tmp.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['speaker','path','age','prediction','status','windows','speech_seconds'])
                for (_,speaker,path,age),(pred,windows,seconds) in zip(dataset.rows,predictions):
                    if pred is None:
                        writer.writerow([speaker,path,age,'','no_speech',0,0])
                        continue
                    delta = pred-age
                    total += abs(delta); squared += delta*delta; signed += delta
                    speakers[speaker].append(abs(delta)); count += 1
                    writer.writerow([speaker,path,age,pred,'ok',windows,seconds])
            tmp.replace(run / f"{corpus}.csv")
            if not count:
                raise ValueError(f'No evaluable speech in {corpus}')
            metrics[corpus] = dict(n=count,n_total=len(dataset),n_no_speech=len(dataset)-count,
                coverage=count/len(dataset),mae=total/count,rmse=math.sqrt(squared/count),bias=signed/count,
                speaker_mae=sum(sum(v)/len(v) for v in speakers.values())/len(speakers))
            print(f"Test {corpus}: {metrics[corpus]}", flush=True)
            write_json(run / "metrics.json", metrics)
            continue
        loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers)
        total = squared = signed = 0.
        speakers = defaultdict(list)
        offset = 0
        tmp = run / f"{corpus}.csv.tmp"
        with tmp.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["speaker", "path", "age", "prediction"])
            for wave, _ in loader:
                for pred in model(wave.to(args.device)).cpu().tolist():
                    if not math.isfinite(pred):
                        raise ValueError(f"Nonfinite prediction on {corpus}")
                    _, speaker, path, age = dataset.rows[offset]
                    delta = pred - age
                    total += abs(delta)
                    squared += delta * delta
                    signed += delta
                    speakers[speaker].append(abs(delta))
                    writer.writerow([speaker, path, age, pred])
                    offset += 1
        tmp.replace(run / f"{corpus}.csv")
        metrics[corpus] = dict(n=offset, mae=total / offset, rmse=math.sqrt(squared / offset),
                               bias=signed / offset,
                               speaker_mae=sum(sum(v)/len(v) for v in speakers.values())/len(speakers))
        print(f"Test {corpus}: {metrics[corpus]}", flush=True)
        write_json(run / "metrics.json", metrics)
