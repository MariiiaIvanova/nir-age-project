"""Combine the published TitaNet-Large and hard-routing TLM checkpoints."""

import importlib.machinery
import pickle
import sys
from pathlib import Path

import torch
from torch import nn

from .tree import Node, TLM


class TreeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in {"__main__", "tlm", "models.tlm"}:
            if name in {"TLM", "NRT"}:
                # The checkpoint uses the older NRT name for child trees.
                return TLM
            if name == "Node":
                return Node
        return super().find_class(module, name)


class NeMoAnnotations(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname):
        return compile(
            b"from __future__ import annotations\n" + self.get_data(self.path),
            self.path, "exec", dont_inherit=True,
        )


class NeMoPython39:
    @staticmethod
    def find_spec(fullname, path=None, target=None):
        if fullname != "nemo.collections.asr.data.huggingface.hf_audio_to_text":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and isinstance(spec.loader, importlib.machinery.SourceFileLoader):
            spec.loader = NeMoAnnotations(fullname, spec.origin)
        return spec


def import_speaker_model():
    import huggingface_hub

    if not hasattr(huggingface_hub, "ModelFilter"):
        # NeMo 1.22 imports this legacy class for Hub search.
        # TitaNet uses restore_from on the local archive.
        class ModelFilter:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("Use the local TitaNet checkpoint with NeMo 1.22")

        huggingface_hub.ModelFilter = ModelFilter

    # NeMo 1.22 ASR modules contain Python 3.10 union type annotations.
    # Postpone their evaluation in this dedicated Python 3.9 worker.
    finder = NeMoPython39()
    if sys.version_info < (3, 10):
        sys.meta_path.insert(0, finder)
    try:
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
    finally:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)

    return EncDecSpeakerLabelModel


class TitaNetTLM(nn.Module):
    def __init__(self, titanet, tree):
        super().__init__()
        with Path(tree).open("rb") as stream:
            self.tree = TreeUnpickler(stream).load()
        self.encoder = import_speaker_model().restore_from(
            str(titanet), map_location=torch.device("cpu")
        )

    def forward(self, windows):
        lengths = torch.full((len(windows),), windows.shape[1], dtype=torch.long, device=windows.device)
        _, embeddings = self.encoder(input_signal=windows, input_signal_length=lengths)
        if embeddings.ndim == 3:
            embeddings = embeddings.mean(dim=1)
        ages = self.tree.predict(embeddings.cpu().numpy(), inference_method="hard")
        return torch.as_tensor(ages, dtype=torch.float32)
