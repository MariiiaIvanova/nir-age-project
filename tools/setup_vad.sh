#!/usr/bin/env bash
# Separate VAD packages; reuse the existing training environment's torch.
set -euo pipefail
cd "$(dirname "$0")/.."
base_python="${1:-../nir_venv/bin/python}"
"$base_python" -m venv .venv-vad
base_site=$("$base_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
vad_site=$(.venv-vad/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$base_site" > "$vad_site/nir_base.pth"
.venv-vad/bin/python -m pip install --no-cache-dir -r requirements-vad.txt
revision=9132cbe62ac78f90abdbc21bcf6ec6cfe9bb4891
source_dir=.venv-vad/brouhaha-source
if [ ! -d "$source_dir/.git" ]; then
    git clone https://github.com/marianne-m/brouhaha-vad.git "$source_dir"
fi
git -C "$source_dir" checkout --detach "$revision"
.venv-vad/bin/python -m pip install --no-cache-dir --no-deps "$source_dir"
mkdir -p weights/brouhaha
cp "$source_dir/models/best/checkpoints/best.ckpt" weights/brouhaha/best.ckpt
.venv-vad/bin/python -m pip check
