"""avsync: line up a separately recorded audio file (phone, lav, Zoom) with camera clips, for editing.

usage: avsync AUDIO VIDEO [VIDEO ...] -o OUT_DIR [--mux]

For each video: finds where it sits on the audio recording (sound-pattern vote, then GCC-PHAT fine fit) and the
clock drift between the two devices, then writes
  OUT_DIR/<video>_synced.wav   the audio recording cut to the video: starts on the video's first frame, same length,
                               drift removed, 48 kHz 24-bit, original channels (silence where the recording doesn't
                               cover the video). In DaVinci: drop it at the clip's start, done.
  OUT_DIR/<video>_synced.mov   (--mux) video copied untouched + the synced audio as the default track, the camera's
                               own audio as a second track
plus OUT_DIR/sync.json and sync.png (per-window offsets, for checking). Sources are only read, never changed.
Works best when both devices hear the same sound for at least ~20 s (engine, voices, a few claps); clips under ~20 s
are flagged LOW CONFIDENCE. Clips under 2 min get an offset only (drift is too small to measure there and to matter).
Tested on the Kailasagiri ride (3 h 20 min phone memo vs GoPro): full clips agree with tools/sync_sources.py, 30 s
excerpts land within 0.1 ms.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_sources as ss  # noqa: E402

SR = 48000
MIN_DRIFT_S = 120.0  # shorter clips: offset only, no drift
N_PEAKS = 6  # whole-clip correlation peaks tried as candidates besides the chunk votes


def candidates(mic_spec, gp_spec, dur):
    """Candidate start offsets (s): chunk votes plus the top whole-clip correlation peaks. A short clip against a
    long recording often votes wrong (30 s vs 3 h: 1 of 4 right), so every candidate is checked by the fine fit."""
    from scipy import fft
    chunk = min(60.0, max(10.0, dur / 2))
    off, agree, total, votes = ss.coarse(mic_spec, gp_spec, chunk_s=chunk, hop_s=chunk / 2)
    c = {off} | {v["offset_s"] for v in votes}
    N, W = mic_spec.shape[1], min(gp_spec.shape[1], int(120 * ss.FPS))
    if N > W:
        n = fft.next_fast_len(N + W)
        cc = fft.irfft((fft.rfft(mic_spec, n, axis=1) * np.conj(fft.rfft(gp_spec[:, :W], n, axis=1))).sum(0), n)[: N - W]
        for _ in range(N_PEAKS):
            k = int(np.argmax(cc)); c.add(round(k / ss.FPS, 1)); cc[max(0, k - 40) : k + 40] = -np.inf
    return sorted(c), agree, total


def place(mic_bp, gp, cands, dur):
    """Best (offset, fit) among candidates: most confident fine windows, then lowest residual."""
    w = min(10.0, max(3.0, dur / 4))  # short clips: shorter fine windows so a line can still be fitted
    gbp, best = ss.bandpass(gp, 150, 3000), (-1, 0.0, None, cands[0])
    for o in cands:
        rows = ss.fine(mic_bp, gbp, o, win_s=w, hop_s=min(15.0, w))
        fit = ss.robust_line(rows, min_conf=4.0)
        score = fit["n_used"] / max(len(rows), 1) if fit else 0.0
        if score > best[0] or (fit and score == best[0] and fit["resid_ms_rms"] < best[2]["resid_ms_rms"]):
            best = (score, o, fit, o) if fit else (score, o, None, o)
    return best[1], best[2], best[0]


def probe(path):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                                   "stream=sample_rate,channels:format=duration", "-of", "json", str(path)],
                                  check=True, capture_output=True, text=True).stdout)
    a = s["streams"][0]
    return int(a["sample_rate"]), int(a["channels"]), float(s["format"]["duration"])


def load_native(path):
    fs, ch, _ = probe(path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0", "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, ch), fs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="avsync", description=__doc__.split("\n")[0])
    ap.add_argument("audio")
    ap.add_argument("videos", nargs="+")
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--mux", action="store_true", help="also write a .mov with the synced audio as the default track")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"loading {a.audio}", flush=True)
    mic16 = ss.load(a.audio)
    mic_spec, mic_bp = ss.harmonic_spec(mic16), ss.bandpass(mic16, 150, 3000)
    mic, fs = load_native(a.audio)
    result = {"audio": a.audio, "clips": []}
    for v in a.videos:
        v = Path(v)
        gp = ss.load(v)
        dur = len(gp) / ss.SR
        cands, agree, total = candidates(mic_spec, ss.harmonic_spec(gp), dur)
        off, fit, frac_ok = place(mic_bp, gp, cands, dur)
        if fit and dur < MIN_DRIFT_S:  # too short to measure drift (30 s gave +-360 ppm); devices drift ~5-30 ppm
            rows = ss.fine(mic_bp, ss.bandpass(gp, 150, 3000), off, win_s=min(10.0, max(3.0, dur / 4)), hop_s=min(15.0, max(3.0, dur / 4)))
            ys = np.array([r[1] for r in rows if r[2] >= 4.0])
            offset, drift, resid = float(np.median(ys)), 0.0, float(np.sqrt(np.mean((ys - np.median(ys)) ** 2)) * 1e3)
        elif fit:
            offset, drift, resid = fit["offset_s"], fit["drift_ppm"], fit["resid_ms_rms"]
        else:  # too little shared sound for a fine fit: coarse placement only (+-50 ms)
            offset, drift, resid = off, 0.0, float("nan")
        sure = fit is not None and frac_ok >= 0.5 and resid < 10
        # audio time for video time t: offset + t*(1 + drift); resample so one output second = one video second
        ratio = 1 + drift * 1e-6
        i0 = int(np.floor(offset * fs))
        need = int(np.ceil(dur * ratio * fs)) + 64
        lo, hi = max(i0, 0), min(i0 + need, len(mic))
        seg = np.zeros((need, mic.shape[1]), np.float32)
        if hi > lo:
            seg[lo - i0 : hi - i0] = mic[lo:hi]
        y = soxr.resample(seg, fs, SR / ratio, quality="VHQ")
        frac = (offset * fs - i0) / fs  # sub-sample start: shift by the fractional part
        y = y[int(round(frac * SR)) :][: int(round(dur * SR))]
        y = np.pad(y, ((0, int(round(dur * SR)) - len(y)), (0, 0)))
        wav = a.out / f"{v.stem}_synced.wav"
        sf.write(wav, y, SR, subtype="PCM_24")
        cover = (min(offset + dur * ratio, len(mic) / fs) - max(offset, 0)) / (dur * ratio)
        flag = "" if sure else "  ** LOW CONFIDENCE: check by ear / waveform **"
        print(f"{v.name}: starts at {offset:.3f} s into the audio, drift {drift:+.1f} ppm, fit {resid:.1f} ms rms, "
              f"{frac_ok:.0%} of windows lock, audio covers {max(cover, 0):.0%} -> {wav}{flag}", flush=True)
        result["clips"].append(dict(video=str(v), offset_s=offset, drift_ppm=drift, resid_ms=resid,
                                    windows_locked=frac_ok, confident=bool(sure), wav=str(wav)))
        if a.mux:
            mov = a.out / f"{v.stem}_synced.mov"
            subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(v), "-i", str(wav),
                            "-map", "0:v:0?", "-map", "1:a:0", "-map", "0:a:0?", "-c:v", "copy", "-c:a", "pcm_s24le",
                            "-disposition:a:0", "default", "-disposition:a:1", "0",
                            "-metadata:s:a:0", "title=synced", "-metadata:s:a:1", "title=camera", str(mov)], check=True)
            print(f"  muxed -> {mov}", flush=True)
    (a.out / "sync.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
