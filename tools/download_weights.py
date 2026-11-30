"""Download official pretrained weights explicitly; training stays offline."""
import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path


# Official torchaudio 2.4.1 bundle files; digests pin the exact downloaded bytes.
TORCHAUDIO_WEIGHTS = {
    'wavlm_base': ('wavlm_base.pth', 377603342,
                   'ee69baa3f5f2dd37493516acd5a5018797dd9fa25fedafc6c7f7ce53e7bd6ce3'),
    'wav2vec2_base': ('wav2vec2_fairseq_base_ls960.pth', 377565405,
                      '1275f890a623b31b9915295dc01d5049c93dc6de8813406c16dfab9b6bd36056'),
    'hubert_base': ('hubert_fairseq_base_ls960.pth', 377565405,
                    '2809382725ea3b9b3d62c8e94168d7587923603cca5e05e50ed3fb65502c5b75'),
}


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(block)
    return sha.hexdigest()


def download_torchaudio(name, directory):
    filename, expected, expected_sha = TORCHAUDIO_WEIGHTS[name]
    url = f'https://download.pytorch.org/torchaudio/models/{filename}'
    target = directory / f'{name}.pth'
    partial = directory / f'{name}.pth.resume'
    if target.exists() and (target.stat().st_size != expected or digest(target) != expected_sha):
        raise ValueError(f'{name} checkpoint mismatch: {target}; inspect before replacing')
    if not target.exists():
        failures = 0
        while not partial.exists() or partial.stat().st_size < expected:
            start = partial.stat().st_size if partial.exists() else 0
            end = min(start + 4 * 1024 * 1024, expected) - 1
            request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{expected}':
                        raise RuntimeError('Server did not return the requested byte range')
                    remaining = end - start + 1
                    with partial.open('ab') as out:
                        while remaining:
                            data = response.read(min(65536, remaining))
                            if not data:
                                raise IOError('Download interrupted before end of range')
                            out.write(data)
                            remaining -= len(data)
                failures = 0
            except (OSError, RuntimeError) as exc:
                current = partial.stat().st_size if partial.exists() else 0
                failures = failures + 1 if current == start else 0
                print(f'Retrying from byte {current}: {exc}', flush=True)
                if failures >= 5:
                    raise
                time.sleep(5)
            size = partial.stat().st_size if partial.exists() else 0
            print(f'{name} download: {size}/{expected} bytes ({100*size/expected:.1f}%)', flush=True)
    candidate = target if target.exists() else partial
    if candidate.stat().st_size != expected:
        raise RuntimeError('Wrong checkpoint size')
    if digest(candidate) != expected_sha:
        raise ValueError(f'{name} checksum mismatch: {candidate}; inspect before retrying')
    # Validate the exact training adapter on CPU before publishing the checkpoint.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
    from extractors import build_extractor
    build_extractor(name, candidate)
    if candidate != target:
        candidate.replace(target)
    print(f'Official {name} checkpoint validated: {target} (SHA-256 {expected_sha})', flush=True)


def download_ecapa(directory):
    """Pinned official SpeechBrain checkpoint; validate before publishing."""
    revision = '0f99f2d0ebe89ac095bcc5903c4dd8f72b367286'
    expected_sha = '0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2'
    url = f'https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/resolve/{revision}/embedding_model.ckpt'
    directory = directory / 'ecapa_tdnn'
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / 'embedding_model.ckpt'
    partial = target.with_suffix('.partial')

    if target.exists():
        if digest(target) != expected_sha:
            raise ValueError(f'ECAPA checksum mismatch: {target}; inspect before replacing')
        candidate = target
    else:
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as response, partial.open('wb') as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
                if digest(partial) != expected_sha:
                    raise ValueError('Downloaded ECAPA checksum mismatch')
                break
            except (OSError, ValueError) as exc:
                if attempt == 2:
                    raise
                print(f'ECAPA download retry: {exc}', flush=True)
        candidate = partial
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
    from extractors.ecapa import EcapaTDNN
    EcapaTDNN(candidate)  # Strict loading of the full state, on CPU only.
    if candidate != target:
        candidate.replace(target)
    manifest = dict(repository='speechbrain/spkrec-ecapa-voxceleb', revision=revision,
                    filename=target.name, sha256=expected_sha, url=url,
                    features='80-bin Fbank, sentence mean normalization, ECAPA output after MFA',
                    pretraining='VoxCeleb1 + VoxCeleb2 training data')
    temporary = directory / 'manifest.tmp'
    temporary.write_text(json.dumps(manifest, indent=2))
    temporary.replace(directory / 'manifest.json')
    print(f'Official ECAPA checkpoint validated: {target}', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--extractor', choices=['whisper_tiny', *TORCHAUDIO_WEIGHTS, 'ecapa_tdnn'], required=True)
    p.add_argument('--directory', type=Path, default=Path('weights'))
    args = p.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.extractor == 'whisper_tiny':
        import whisper
        whisper.load_model('tiny', device='cpu', download_root=str(args.directory))
    elif args.extractor in TORCHAUDIO_WEIGHTS:
        download_torchaudio(args.extractor, args.directory)
    else:
        download_ecapa(args.directory)
    print(f'Official {args.extractor} weights ready in {args.directory}')


if __name__ == '__main__':
    main()
