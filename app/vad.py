"""Brouhaha adapter and read-only speech interval cache (16 kHz sample indices)."""
import hashlib
import json
import os
import sqlite3
from pathlib import Path


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class SpeechCache:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self._connection = None
        self._pid = None

    def connection(self):
        if self._pid != os.getpid():
            self._connection = sqlite3.connect(self.path.as_uri() + '?mode=ro', uri=True)
            self._pid = os.getpid()
        return self._connection

    def get(self, path):
        row = self.connection().execute(
            'SELECT samples, intervals, status, source_size, source_mtime FROM recordings WHERE path=?', (str(path),)).fetchone()
        if row is None or row[2] == 'error':
            raise ValueError(f'Missing or failed VAD entry: {path}')
        stat = Path(path).stat()
        if (stat.st_size, stat.st_mtime_ns) != (row[3], row[4]):
            raise ValueError(f'Audio changed since VAD preparation: {path}')
        return row[0], json.loads(row[1]), row[2]

    def __getstate__(self):
        return dict(path=self.path, _connection=None, _pid=None)


def sample_intervals(segments, samples, rate=16000):
    """Clamp, sort and merge overlaps; never fill non-speech gaps."""
    merged = []
    for start, end in sorted((max(0, round(a*rate)), min(samples, round(b*rate))) for a,b in segments):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


class BrouhahaDetector:
    def __init__(self, checkpoint, device='cuda', threshold=.780):
        import torch
        from pyannote.audio import Model
        from brouhaha.pipeline import RegressiveActivityDetectionPipeline
        model = Model.from_pretrained(str(checkpoint), strict=True)
        model.eval()
        model.to(torch.device(device))
        self.pipeline = RegressiveActivityDetectionPipeline(segmentation=model)
        self.pipeline.instantiate(dict(onset=threshold, offset=threshold,
                                       min_duration_on=0., min_duration_off=0.))
        self.pipeline.to(torch.device(device))

    def __call__(self, waveform):
        result = self.pipeline({'waveform': waveform.unsqueeze(0), 'sample_rate': 16000})
        return sample_intervals(((s.start,s.end) for s in result['annotation'].get_timeline().support()), len(waveform))
