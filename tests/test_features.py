import numpy as np

from chirpwatcher.config import DEFAULTS
from chirpwatcher.features import compute, sound_seconds_in

SR = 32000


def _noise(sec, level=1e-3, seed=0):
    return (np.random.default_rng(seed).standard_normal(int(sec * SR)) * level).astype(np.float32)


def test_silence_has_no_syllables():
    r = compute(_noise(3), SR, DEFAULTS["tier1"])
    assert r.n_syllables == 0
    assert r.sound_sec < 0.05


def test_tone_bursts_are_counted():
    x = _noise(3)
    t = np.arange(int(0.1 * SR)) / SR
    burst = 0.3 * np.sin(2 * np.pi * 3000 * t).astype(np.float32)
    for start in (0.5, 1.0, 1.5, 2.0):
        i = int(start * SR)
        x[i:i + burst.size] += burst
    r = compute(x, SR, DEFAULTS["tier1"])
    assert r.n_syllables == 4
    assert 0.3 < r.sound_sec < 0.5
    assert r.entropy < -2  # tonal
    assert sound_seconds_in(r, 0.0, 1.25) > 0.15
    assert sound_seconds_in(r, 2.5, 3.0) == 0
