"""The real world under the rebuilt exhaust: the GoPro's own audio, minus the wind.

The rebuilt exhaust comes from another ride, so on its own it sounds detached:
no tyres, no passing trucks, no horns, no road. The GoPro heard all of that.
In the paired data the GoPro and the jacket mic share events mostly in
300-1200 Hz (band-energy correlation ~0.5); below ~250 Hz the GoPro is mostly wind,
and above ~5 kHz the jacket mic (inside the jacket) hears almost nothing.
So: match-EQ the GoPro to the jacket mic's response, keep 250 Hz-5 kHz, duck it
whenever the GoPro's low end shows a gust, and lay it under the exhaust.
"""
import numpy as np
from scipy import signal

from .audio import SR, moving_avg
from .baselines import apply_match_eq

BAND = (250.0, 5000.0)
GAIN_DB = -12.0  # relative to the match-EQ level; val spans: band corr 0.423 -> 0.444, level err +0.3 dB (tools/calib_ambience.py)
GUST_DB = 4.0  # duck when the GoPro's <150 Hz energy is this far above its running median
DUCK_DB = -14.0  # how far a full gust ducks the layer


def gust_duck(gopro, n_out):
    """Per-sample gain in [10^(DUCK_DB/20), 1]: 1 in calm stretches, down during gusts."""
    lo = signal.sosfilt(signal.butter(4, 150, "lowpass", fs=SR, output="sos"), gopro)
    e = 10 * np.log10(moving_avg(lo.astype(np.float64) ** 2, 4800)[::2400] + 1e-12)  # 100 ms, 50 ms hop
    base = signal.medfilt(e, 2 * int(10 / 0.05) + 1)  # 10 s running median: the steady wind floor
    over = np.clip((e - base - GUST_DB) / 6.0, 0, 1)  # 0 calm .. 1 strong gust
    over = moving_avg(over, 5)  # 250 ms attack/release
    g_db = DUCK_DB * over
    return np.interp(np.arange(n_out), np.arange(len(g_db)) * 2400, 10 ** (g_db / 20)).astype(np.float32)


def ambience(gopro, eq_db, gain_db=GAIN_DB):
    """The ambience layer for a GoPro recording (same length), at the jacket-mic level."""
    y = apply_match_eq(gopro, eq_db)
    y = signal.sosfiltfilt(signal.butter(2, BAND, "bandpass", fs=SR, output="sos"), y)
    return (y * gust_duck(gopro, len(y)) * 10 ** (gain_db / 20)).astype(np.float32)


OFF_GAIN_DB = 3.0  # engine-off bed vs the jacket mic after shut-off: night1/night2/GX020243 -5 / +1 / 0 dB


def off_bed(gopro, eq_db):
    """Engine off: the GoPro's world at the level and colour the jacket mic would hear it: the ambience layer
    (match-EQ, 250 Hz-5 kHz, gusts ducked) at OFF_GAIN_DB. Scaling the raw GoPro to the exhaust's level made
    traffic and rolling wind ~12 dB too loud after shut-off (Sid, night2 v9); match-EQ alone still +3..+5 dB."""
    return ambience(gopro, eq_db, OFF_GAIN_DB)


OFFROAD_GAIN_DB = -6.0  # --offroad: the GoPro's world up front (impacts, gravel, suspension, tyres; slow = little wind).
# Kailasagiri trail vs the clean mic (tools/offroad_eval.py): -12 / -6 / -3 / 0 dB -> tone error 0.9 / 2.0 / 2.8 / 3.8 dB,
# bump-timing r 0.03 / 0.04 / 0.05 / 0.06 (weak); -6 = Sid's hybrid at half the tone cost. Ears decide: --ambience DB
OFFROAD_WIND_DB = -18.0  # --offroad: some real wind (<250 Hz, gusts ducked) kept under the exhaust, re its RMS: the
                         # feeling of movement (Sid: "slight wind gives that feeling of movement in the offroad")


def wind_layer(gopro, ref_rms, rel_db=OFFROAD_WIND_DB):
    """The GoPro's own low band (the wind the ambience layer cuts), gusts ducked, at rel_db re ref_rms."""
    y = signal.sosfiltfilt(signal.butter(2, BAND[0], "lowpass", fs=SR, output="sos"), gopro) * gust_duck(gopro, len(gopro))
    return (y * ref_rms / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 10 ** (rel_db / 20)).astype(np.float32)
