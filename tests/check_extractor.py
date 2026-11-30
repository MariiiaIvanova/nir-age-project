"""Real-audio forward/backward and memory check for a selected extractor.

Does not create an experiment or modify pretrained weights. Example:
python tests/check_extractor.py --extractor wavlm_base --weights weights/wavlm_base.pth
"""
import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from audio_data import AgeDataset
from model import AgeRegressor
from train import update
from vad import SpeechCache



def prepare_batch(splits, vad_cache, batch_size):
    """Read the list once; inspect only a bounded, seeded sample of audio files."""
    print('Preparation: reading train.txt (no full audio scan)', flush=True)
    lines = [line for line in (splits / 'train.txt').read_text().splitlines() if line.strip()]
    random.Random(42).shuffle(lines)
    cache = SpeechCache(vad_cache) if vad_cache else None
    selected, ages = [], set()
    limit = min(len(lines), max(100, batch_size * 10))
    print(f'Preparation: selecting {batch_size} speech recordings; at most {limit} candidates', flush=True)
    try:
        for checked, line in enumerate(lines[:limit], 1):
            _, _, rest = line.split(maxsplit=2)
            path, age = rest.rsplit(maxsplit=1)
            age = float(age)
            if cache and cache.get(path)[2] == 'no_speech':
                continue
            # CCC requires different target ages, including for a batch of two.
            if len(selected) == batch_size - 1 and ages == {age}:
                continue
            selected.append(line)
            ages.add(age)
            print(f'Preparation: selected {len(selected)}/{batch_size} (candidate {checked})', flush=True)
            if len(selected) == batch_size:
                break
    finally:
        if cache and cache._connection is not None:
            cache._connection.close()
    if len(selected) != batch_size:
        raise ValueError(f'Could not select {batch_size} speech recordings with different ages '
                         f'from {limit} candidates; inspect the split or reduce batch-size')
    # Reuse production preprocessing; the temporary list is removed automatically.
    with tempfile.TemporaryDirectory(prefix='nir-extractor-check-') as temporary:
        subset = Path(temporary) / 'train.txt'
        subset.write_text('\n'.join(selected) + '\n')
        ds = AgeDataset(subset, training=True, seconds=4, vad_cache=vad_cache)
        items = []
        for i in range(len(ds)):
            print(f'Preparation: loading audio {i + 1}/{len(ds)}', flush=True)
            items.append(ds[i])
        batch = torch.utils.data.default_collate(items)
        mean_age = sum(row[-1] for row in ds.rows) / len(ds)
        if ds.cache and ds.cache._connection is not None:
            ds.cache._connection.close()
    return batch, mean_age


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--extractor', required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--splits', type=Path, default=Path('output/native/validation_seed42'))
    p.add_argument('--vad-cache', type=Path, help='Completed Brouhaha speech.sqlite')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--steps', type=int, default=2, help='Optimizer steps on the same real-audio batch')
    p.add_argument('--parallel-encoder', action='store_true',
                   help='Split the global batch across exactly two visible GPUs, as in training')
    args = p.parse_args()
    if args.batch_size < 2 or args.threads < 1 or args.steps < 2:
        p.error('batch-size >= 2, threads >= 1 and steps >= 2 are required')
    torch.set_num_threads(args.threads)
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; use --device cpu or select a free GPU')
    if args.parallel_encoder:
        if args.device != 'cuda' or torch.cuda.device_count() != 2:
            p.error('--parallel-encoder requires CUDA and exactly two visible GPUs')
        if args.extractor == 'ecapa_tdnn':
            p.error('ECAPA does not support parallel-encoder: its adapter requires shared BatchNorm statistics')
    devices = list(range(2 if args.parallel_encoder else 1)) if args.device == 'cuda' else []

    def synchronize():
        for device in devices:
            torch.cuda.synchronize(device)

    print(json.dumps(dict(extractor=args.extractor, batch_size=args.batch_size,
                          parallel_encoder=args.parallel_encoder,
                          cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                          devices=[dict(logical_device=i, name=torch.cuda.get_device_name(i))
                                   for i in devices])), flush=True)
    random.seed(42)
    torch.manual_seed(42)
    batch, mean_age = prepare_batch(args.splits, args.vad_cache, args.batch_size)
    assert batch[0].shape == (args.batch_size, 64000)
    assert batch[1].unique().numel() > 1
    print('Preparation: batch ready; loading model weights', flush=True)
    model = AgeRegressor(args.extractor, args.weights, mean_age,
                         parallel_encoder=args.parallel_encoder).to(args.device)
    assert all(p.requires_grad for p in model.encoder.parameters())
    shape = []
    # Observe gathered features, not hooks running concurrently on encoder replicas.
    def capture(module, inputs):
        shape[:] = list(inputs[0].shape)
    hook = model.tdnn.register_forward_pre_hook(capture)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    synchronize()
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    print(f'Model ready: starting {args.steps} optimizer steps', flush=True)
    started = time.perf_counter()
    step_seconds = []
    for step in range(args.steps):
        model.train()
        synchronize()
        step_started = time.perf_counter()
        loss, norm = update(model, optimizer, batch, args.device, 'ccc')
        synchronize()
        step_seconds.append(time.perf_counter() - step_started)
        assert math.isfinite(norm) and norm > 0
        encoder_norm = sum(p.grad.detach().square().sum().item() for p in model.encoder.parameters() if p.grad is not None)**.5
        assert math.isfinite(encoder_norm) and encoder_norm > 0
        assert shape[:2] == [args.batch_size, model.encoder.output_dim]
        print(json.dumps(dict(step=step, loss=loss, gradient_norm=norm, encoder_gradient_norm=encoder_norm, features_shape=shape, step_seconds=step_seconds[-1])), flush=True)
    model.eval()
    with torch.inference_mode():
        first=model(batch[0][:2].to(args.device)); second=model(batch[0][:2].to(args.device))
        assert torch.equal(first, second)
        assert torch.isfinite(first).all()
    hook.remove()
    synchronize()
    memory = [dict(logical_device=i,
                   peak_allocated_mib=torch.cuda.max_memory_allocated(i)/1024**2,
                   peak_reserved_mib=torch.cuda.max_memory_reserved(i)/1024**2)
              for i in devices]
    print(json.dumps(dict(device=args.device, check_seconds=time.perf_counter()-started,
                          status='PASS', extractor=args.extractor, batch_size=args.batch_size,
                          parallel_encoder=args.parallel_encoder, steps=args.steps,
                          step_seconds=step_seconds,
                          mean_step_seconds_after_first=sum(step_seconds[1:])/len(step_seconds[1:]),
                          gpu_memory=memory,
                          peak_allocated_mib=memory[0]['peak_allocated_mib'] if memory else None,
                          peak_reserved_mib=memory[0]['peak_reserved_mib'] if memory else None)), flush=True)


if __name__ == '__main__':
    main()
