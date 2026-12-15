"""Extractor selection. Each adapter accepts [B,T] and returns [B,D,T']."""


EXTRACTOR_DEPTHS = {'omniasr_w2v_300m': 24}


def build_extractor(name, weights, *, layers=None):
    if layers is not None and name not in EXTRACTOR_DEPTHS:
        raise ValueError(f'Extractor {name!r} does not support selecting layers')
    if name == 'whisper_tiny':
        from .whisper import WhisperTiny
        return WhisperTiny(weights)
    if name == 'wavlm_base':
        from .wavlm import WavLMBase
        return WavLMBase(weights)
    if name == 'wav2vec2_base':
        from .wav2vec2 import Wav2Vec2Base
        return Wav2Vec2Base(weights)
    if name == 'hubert_base':
        from .hubert import HuBERTBase
        return HuBERTBase(weights)
    if name == 'ecapa_tdnn':
        from .ecapa import EcapaTDNN
        return EcapaTDNN(weights)
    if name == 'xeus':
        from .xeus import XEUS
        return XEUS(weights)
    if name == 'nest_large':
        from .nest import NestLarge
        return NestLarge(weights)
    if name == 'omniasr_w2v_300m':
        from .omniasr import OmniASRW2V300M
        return OmniASRW2V300M(weights, num_layers=layers)
    raise NotImplementedError(f'Extractor {name!r} has no implementation yet')
