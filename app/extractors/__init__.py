"""Extractor selection. Each adapter accepts [B,T] and returns [B,D,T']."""


def build_extractor(name, weights):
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
    raise NotImplementedError(f'Extractor {name!r} has no implementation yet')
