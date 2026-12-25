"""sanotts: a self-contained, numpy-only sanoTTS inference package.

    import sanotts
    result = sanotts.synthesize("Hello world", voice="heart")
    # result.audio: float32 mono waveform in [-1, 1]
    # result.sample_rate: int, e.g. 24000

For repeated synthesis, reuse a Synthesizer instead of calling
synthesize() (which reloads the voice pack every time):

    synth = sanotts.Synthesizer(voice="heart")
    a = synth.synthesize("First sentence.")
    b = synth.synthesize("Second sentence.")

Voices are resolved either from a local directory (--voice-dir / voice_dir=)
or downloaded by name into ~/.cache/sanotts/.
"""

from __future__ import annotations

from .engine import SynthesisResult, Synthesizer, synthesize
from .frontend import FrontendError
from .voicepack import VoicePackError

__all__ = [
    "SynthesisResult",
    "Synthesizer",
    "synthesize",
    "FrontendError",
    "VoicePackError",
]

__version__ = "0.10.0"
