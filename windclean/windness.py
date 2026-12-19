"""How windy a recording is, per 10 ms label frame: sub-fundamental rumble vs the exhaust band.

Wind on a mic is a broadband low rumble; the exhaust lives mostly 100-1500 Hz. dB of 10-30 Hz
energy minus 100-1500 Hz energy, 0.3 s average, at label frames (centred i*10 ms + 0.256 s).
Used to keep windy stretches of the (unpaired, windy) XPulse memos out of the bank.
"""
import numpy as np
from scipy import signal

from .audio import SR, moving_avg


def windness(x, n_frames=None, t0=0.256):
    lo = signal.sosfiltfilt(signal.butter(4, [10, 30], "bandpass", fs=SR, output="sos"), x)
    hi = signal.sosfiltfilt(signal.butter(4, [100, 1500], "bandpass", fs=SR, output="sos"), x)
    e = lambda z: moving_avg(z.astype(np.float64) ** 2, int(0.3 * SR))[int(t0 * SR) :: 480]
    w = 10 * np.log10(e(lo) + 1e-12) - 10 * np.log10(e(hi) + 1e-12)
    if n_frames is not None:
        w = np.pad(w[:n_frames], (0, max(0, n_frames - len(w))), mode="edge")
    return w.astype(np.float32)
