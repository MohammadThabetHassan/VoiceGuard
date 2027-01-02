"""Spectral (in-signal) watermarking for synthesized audio.

This is the *robust* provenance layer: an 18 kHz tone whose sign flips at random from
sample to sample, in a pattern seeded from the watermark_id. The flips spread it into a
very faint hiss over all frequencies (-53 dB at the amplitude the API uses). Because the
mark lives in the audio itself, it is still found after MP3, a cut at the start or a
change of volume, which strip or break file metadata. Recapture through a loudspeaker
has not been tested.

This is distinct from — and complementary to — the *cryptographic* provenance
layer in ``c2pa_sign``, which embeds a real, signed C2PA manifest (metadata) into
the file. The synthesis API applies both: the C2PA manifest for verifiable,
standards-compliant provenance and this spectral mark for re-encode robustness.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from math import gcd

import numpy as np

logger = logging.getLogger(__name__)

# An 18 kHz carrier is only inaudible if the sample rate can carry it above
# ~16 kHz. Below this, a clamped carrier lands in the audible band.
MIN_INAUDIBLE_CARRIER_HZ = 16000.0

WATERMARK_SR = 48000  # every engine's output is marked at this rate
_MAX_LOST_S = 10.0  # how much may have been cut off the start
_MAX_ADDED_S = 1.0  # how much silence an encoder may have put in front


def _clamp_carrier(carrier_hz: float, sr: int) -> float:
    """Clamp carrier below Nyquist."""
    nyquist = sr / 2
    return min(carrier_hz, nyquist - 100.0)


def ensure_carrier_sr(
    audio: np.ndarray,
    sr: int,
    carrier_hz: float = 18000.0,
    min_carrier_hz: float = MIN_INAUDIBLE_CARRIER_HZ,
) -> tuple[np.ndarray, int]:
    """Resample *audio* up if *sr* is too low to carry an inaudible watermark tone.

    A carrier needs Nyquist (sr/2) comfortably above ``min_carrier_hz`` or the
    clamped carrier becomes audible (the Kokoro bug: 18 kHz carrier on 24 kHz
    audio clamps to 11.9 kHz). Returns ``(audio, sr)`` — possibly at a higher
    sample rate; a no-op when *sr* already suffices.
    """
    if sr / 2 - 100.0 >= min_carrier_hz:
        return np.asarray(audio, dtype=np.float32), sr
    target_sr = max(int(2 * (carrier_hz + 2000.0)), 48000)
    return to_rate(audio, sr, target_sr), target_sr


def to_rate(audio: np.ndarray, sr: int, target_sr: int) -> np.ndarray:
    """*audio* resampled to *target_sr*."""
    audio = np.asarray(audio, dtype=np.float32)
    if sr == target_sr:
        return audio
    from scipy.signal import resample_poly

    g = gcd(target_sr, sr)
    return resample_poly(audio, target_sr // g, sr // g).astype(np.float32)


def _prng_sequence(seed: str, length: int) -> np.ndarray:
    """Reproducible ±1 spreading code from a string seed."""
    rng = np.random.default_rng(int(hashlib.sha256(seed.encode()).hexdigest(), 16) % (2**32))
    return rng.choice([-1.0, 1.0], size=length).astype(np.float32)


def _reference(watermark_id: str, length: int, sr: int, carrier_hz: float) -> np.ndarray:
    """The mark itself at amplitude 1. A longer one starts with the shorter one."""
    t = np.arange(length, dtype=np.float32) / sr
    return np.sin(2 * np.pi * carrier_hz * t) * _prng_sequence(watermark_id, length)


def embed(
    audio: np.ndarray,
    sr: int = 22050,
    watermark_id: str | None = None,
    amplitude: float = 0.002,
    carrier_hz: float = 18000.0,
) -> tuple[np.ndarray, str]:
    """Embed a spectral watermark into *audio* (float32, normalised to [-1, 1]).

    Args:
        audio: 1-D float32 PCM samples.
        sr: Sample rate.
        watermark_id: Unique ID for this watermark; auto-generated if None.
        amplitude: Watermark signal amplitude (inaudible ≤ 0.005 typical).
        carrier_hz: Carrier frequency in Hz (should be > 16 kHz for inaudibility).

    Returns:
        (watermarked_audio, watermark_id)
    """
    if watermark_id is None:
        watermark_id = str(uuid.uuid4())

    carrier_hz = _clamp_carrier(carrier_hz, sr)
    if carrier_hz < MIN_INAUDIBLE_CARRIER_HZ:
        logger.warning(
            "Watermark carrier clamped to %.0f Hz at sr=%d Hz — this is AUDIBLE; "
            "call ensure_carrier_sr() to resample up before embed().",
            carrier_hz,
            sr,
        )

    watermark = amplitude * _reference(watermark_id, len(audio), sr, carrier_hz)

    return (audio + watermark).clip(-1.0, 1.0), watermark_id


def detect(
    audio: np.ndarray,
    sr: int = 22050,
    watermark_id: str = "",
    carrier_hz: float = 18000.0,
    threshold: float = 7.0,
) -> tuple[bool, float]:
    """Detect whether *audio* contains the watermark of *watermark_id*.

    Speech is hundreds of times louder than the mark, but only in some frequencies, so both
    are first brought to the same loudness in every frequency. Then the mark is looked for
    at every shift that a cut or an encoder can cause.

    Returns:
        (detected: bool, score: float)
        The score is the best match in standard deviations of a chance match. The best of
        half a million shifts reaches about 5 by chance; 7 happens once in a million files.
    """
    from scipy.fft import irfft, next_fast_len, rfft
    from scipy.ndimage import uniform_filter1d

    audio = np.asarray(audio, dtype=np.float32)
    lost, added = int(_MAX_LOST_S * sr), int(_MAX_ADDED_S * sr)
    reference = _reference(watermark_id, len(audio) + lost, sr, _clamp_carrier(carrier_hz, sr))
    n = next_fast_len(len(audio) + len(reference), real=True)
    spectrum = rfft(audio, n)
    loudness = uniform_filter1d(np.abs(spectrum), 513) + 1e-12
    match = irfft(spectrum / loudness * np.conj(rfft(reference, n)), n)
    shifts = np.r_[match[-lost:], match[:added]]
    score = float(shifts.max() / (shifts.std() + 1e-12))
    return score > threshold, score
