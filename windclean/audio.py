"""Audio I/O shared by training, eval and the CLI."""
import shutil
import subprocess

import numpy as np

SR = 48000
REF_DBFS = -20.0


def ensure_ffmpeg():
    """Use the system ffmpeg if there is one; otherwise fetch a static build once (static-ffmpeg) and put it on PATH."""
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return
    print("ffmpeg not found: downloading a copy for windclean (once, ~80 MB)...", flush=True)
    import static_ffmpeg
    static_ffmpeg.add_paths()


def load_any(path, sr=SR):
    """Decode the first audio stream of any ffmpeg-readable file to mono float32."""
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0",
         "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def rms_db(x):
    return 10 * np.log10(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12)


def norm_gain(x, ref_db=REF_DBFS):
    """Linear gain that brings x to ref_db RMS (whole-file normalisation)."""
    return float(10 ** ((ref_db - rms_db(x)) / 20))


def moving_avg(x, n):
    """Centred n-sample box average, same length and alignment as np.convolve(x, ones(n)/n, "same"),
    in O(len) (direct convolution with a 1 s box over a whole ride takes hours)."""
    x = np.asarray(x, np.float64)
    c = np.concatenate([[0.0], np.cumsum(np.pad(x, (n // 2, n - 1 - n // 2)))])
    return (c[n:] - c[:-n])[: len(x)] / n
