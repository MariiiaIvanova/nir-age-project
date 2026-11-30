import math
import random

import torch
import torchaudio
from torch.utils.data import Dataset, Sampler
from vad import SpeechCache


def read_audio(path):
    waveform, rate = torchaudio.load(str(path), backend="ffmpeg")
    if rate <= 0 or waveform.numel() == 0 or not torch.isfinite(waveform).all():
        raise ValueError(f"Empty or nonfinite audio: {path}")
    return waveform, rate


class AgeDataset(Dataset):
    def __init__(self, path, training=False, seconds=4, vad_cache=None):
        self.samples = int(seconds * 16000)
        self.training = training
        self.cache = SpeechCache(vad_cache) if vad_cache else None
        self.rows = []
        self.excluded = []
        with path.open() as f:
            for line in f:
                corpus, speaker, rest = line.strip().split(maxsplit=2)
                path, age = rest.rsplit(maxsplit=1)
                row = (corpus, speaker, path, float(age))
                if training and self.cache and self.cache.get(path)[2] == 'no_speech':
                    self.excluded.append(row)
                else:
                    self.rows.append(row)

    def __len__(self):
        return len(self.rows)

    def waveform(self, index):
        _, _, path, _ = self.rows[index]
        waveform, rate = read_audio(path)
        x = waveform.mean(dim=0)
        if rate != 16000:
            x = torchaudio.functional.resample(x, rate, 16000)
        if self.cache:
            samples, intervals, status = self.cache.get(path)
            if len(x) != samples:
                raise ValueError(f'Audio length changed since VAD: {path}')
            if status == 'no_speech':
                return x[:0]
            x = torch.cat([x[a:b] for a,b in intervals])
        return x

    def __getitem__(self, index):
        x = self.waveform(index)
        age = self.rows[index][-1]
        if not len(x):
            raise ValueError('No detected speech; use recording-level evaluation for coverage reporting')
        extra = len(x) - self.samples
        if extra > 0:
            start = random.randint(0, extra) if self.training else extra // 2
            x = x[start:start + self.samples]
        elif extra < 0:
            x = repeat_to_length(x, self.samples) if self.cache else torch.nn.functional.pad(x, (0, -extra))
        return normalize(x), torch.tensor(age, dtype=torch.float32)


def normalize(x):
    peak = x.abs().max()
    return x / peak if peak > 1e-6 else x


def repeat_to_length(x, samples):
    if not len(x):
        raise ValueError('Cannot repeat empty speech')
    return x.repeat(math.ceil(samples / len(x)))[:samples]


def speech_windows(x, samples):
    """Non-overlapping windows; weight counts original samples, not repetitions."""
    for start in range(0, len(x), samples):
        part = x[start:start+samples]
        yield normalize(repeat_to_length(part, samples)), len(part)


class FullEpochBatches(Sampler):
    """Merge a final singleton into the preceding batch (BatchNorm and CCC)."""
    def __init__(self, size, batch):
        if min(size, batch) < 2:
            raise ValueError("Training requires at least two examples per batch")
        self.size = size
        self.batch = batch

    def __iter__(self):
        order = torch.randperm(self.size).tolist()
        start = 0
        while start < self.size:
            end = start + self.batch
            if end == self.size - 1:
                end += 1
            yield order[start:end]
            start = end

    def __len__(self):
        return math.ceil(self.size / self.batch) - int(self.size % self.batch == 1)


class SpeechWindowDataset(torch.utils.data.IterableDataset):
    """Stream windows across recordings without keeping all audio in memory."""
    def __init__(self, recordings):
        self.recordings = recordings

    def __iter__(self):
        worker = torch.utils.data.get_worker_info()
        start, stride = (worker.id, worker.num_workers) if worker else (0, 1)
        for index in range(start, len(self.recordings), stride):
            x = self.recordings.waveform(index)
            for wave, weight in speech_windows(x, self.recordings.samples):
                yield wave, weight, index
