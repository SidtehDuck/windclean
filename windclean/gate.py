"""Engine state from GoPro data: moving / idling / off, per 10 ms frame.

- Moving vs stopped: GoPro accelerometer energy 20-60 Hz (riding ~ -2 dB,
  stopped ~ -20 dB on GX010242). Moving => engine on, use the tracked RPM.
- Stopped: there is no wind, so the GoPro mic hears the idle directly. Idle
  harmonics (8-16 Hz f0, hand-built salience) present => idling at that f0;
  absent => engine off (a passing truck can't fake a steady idle pitch).
Measured on GX010242: idle salience 1.01 (steady 12.9 Hz) vs engine-off -0.28.
"""
import sys
from pathlib import Path

import numpy as np
from scipy import signal

from . import pitch
from .audio import SR, moving_avg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gpmf_imu import read_imu  # noqa: E402

MOVING_DB = -10.0  # only clearly-riding vibration; stopped/handled ~ -17..-20 dB, slow riding falls to the audio rules
AUDIBLE_SAL = 0.6  # GoPro clearly hears an engine at the tracked RPM (little wind at low speed)
IDLE_SAL = 0.4
LOWEND_DB = -30.0  # GoPro <120 Hz energy (input at -20 dBFS): engine on -23..-27 dB, ignition off -33..-35 dB
IDLE_RANGE = (8.0, 16.0)
RESTART_DB = LOWEND_DB + 6  # GoPro low end that only riding wind reaches (engine-off latch release)


def imu_motion_db(gpmf_path, duration_s, n_frames):
    """Accelerometer 20-60 Hz energy (dB, 1 s smoothed) per 10 ms frame centred at j*10 ms."""
    acc = read_imu(gpmf_path)["ACCL"]
    fs = len(acc) / duration_s
    y = signal.sosfiltfilt(signal.butter(4, [20, 60], "bandpass", fs=fs, output="sos"), acc - acc.mean(0), axis=0)
    e = moving_avg((y ** 2).sum(1), int(fs))
    t_imu = np.arange(len(e)) / fs
    return 10 * np.log10(np.interp(np.arange(n_frames) * 0.01, t_imu, e) + 1e-12)


ROUGH_DB = (6.0, 10.0)  # GoPro accel 1-12 Hz (bumps), dB per second: tarmac 0..5 (median), Spiti off-road 10.8


def roughness(gpmf_path, duration_s, n_frames):
    """0 (smooth tarmac) .. 1 (off-road) per 10 ms frame, from the camera's bump energy, 3 s median.
    Off-road throttle is twitchy by nature, so v9's smooth-rider assumption must not apply there (Sid, Kaza-Manali)."""
    acc = read_imu(gpmf_path)["ACCL"]
    fs = len(acc) / duration_s
    y = signal.sosfiltfilt(signal.butter(2, [1, 12], "bandpass", fs=fs, output="sos"), acc - acc.mean(0), axis=0)
    e = 10 * np.log10(moving_avg((y ** 2).sum(1), int(fs))[:: max(int(fs) // 10, 1)] + 1e-12)  # 1 s energy, 0.1 s hop
    e = signal.medfilt(e, 31)
    r = np.clip((e - ROUGH_DB[0]) / (ROUGH_DB[1] - ROUGH_DB[0]), 0, 1)
    return np.interp(np.arange(n_frames) * 0.01, np.arange(len(r)) * duration_s / len(r), r)


def idle_evidence(gopro48, n_frames):
    """(idle salience, idle f0) per 10 ms frame centred at j*10 ms, 2 s median-smoothed."""
    zp = np.zeros(pitch.N_FFT * 12 // 2, np.float32)
    sal = pitch.salience(pitch.downsample(np.concatenate([zp, gopro48, zp])))[:, :n_frames]
    band = (pitch.F0_GRID >= IDLE_RANGE[0]) & (pitch.F0_GRID <= IDLE_RANGE[1])
    s = sal[band]
    best = signal.medfilt(s.max(0), 201)
    f0 = signal.medfilt(pitch.F0_GRID[band][s.argmax(0)], 201)
    pad = n_frames - len(best)
    if pad > 0:
        best, f0 = np.pad(best, (0, pad), mode="edge"), np.pad(f0, (0, pad), mode="edge")
    return best, f0


def salience_at(gopro48, f0, n_frames):
    """GoPro hand-built salience at a given f0 track, 2 s median-smoothed."""
    zp = np.zeros(pitch.N_FFT * 12 // 2, np.float32)
    sal = pitch.salience(pitch.downsample(np.concatenate([zp, gopro48, zp])))[:, :n_frames]
    idx = np.clip(np.round(np.log2(np.maximum(f0[: sal.shape[1]], 7.5) / pitch.F0_GRID[0]) * 96).astype(int), 0, len(pitch.F0_GRID) - 1)
    v = signal.medfilt(sal[idx, np.arange(sal.shape[1])], 201)
    return np.pad(v, (0, max(0, n_frames - len(v))), mode="edge")


def lowend_db(gopro48, n_frames):
    """GoPro <120 Hz energy (wind + engine rumble), dB, 1 s average, per 10 ms frame."""
    y = signal.sosfilt(signal.butter(4, 120, "lowpass", fs=SR, output="sos"), gopro48)
    e = moving_avg(y.astype(np.float64) ** 2, SR)[::480][:n_frames]
    return 10 * np.log10(np.pad(e, (0, max(0, n_frames - len(e))), mode="edge") + 1e-12)


def engine_state(gopro48, motion_db, f0_tracked):
    """Engine on if any of: camera moving (sustained IMU vibration), idle harmonics present, the GoPro
    clearly hears an engine at the tracked RPM, or there's wind/engine rumble in the low end.
    Engine off = stopped, quiet and no engine pitch (a passing truck fails the pitch tests).
    Returns (engine_on, f0, moving)."""
    n = len(f0_tracked)
    moving = signal.medfilt((motion_db[:n] > MOVING_DB).astype(float), 301) > 0.5  # >= ~3 s: handling the bike is short, riding is sustained
    idle_s, idle_f0 = idle_evidence(gopro48, n)
    sal_tr = salience_at(gopro48, f0_tracked, n)
    idling = ~moving & (idle_s > IDLE_SAL)
    audible = sal_tr > AUDIBLE_SAL
    lo = lowend_db(gopro48, n)
    rumble = lo > LOWEND_DB
    # camera moving (getting off, pushing the bike) or handling thumps, but the audio says no engine: no pitch at
    # the tracked RPM, no idle, little low end (no wind) -> off. Dead quiet + no idle overrides a stray pitch too
    # (a passing vehicle or a voice). Sid on GX020243 after shutdown: "generates random revs when it shouldn't".
    quiet = (sal_tr < 0.2) & (idle_s < 0) & (lo < LOWEND_DB + 3)
    dead = (idle_s < 0) & (lo < LOWEND_DB - 2)
    on = (((moving | rumble) & ~quiet) | idling | audible) & ~dead
    on = signal.medfilt(on.astype(float), 101) > 0.5  # no state shorter than ~1 s
    # an engine can't restart silently: once off, stay off until idle, a clear engine pitch or riding-speed wind
    # (rolling on after a shut-off keeps some rumble, -27..-25 dB; riding is louder). Sid on night1/night2 v9.
    restart = signal.medfilt(((idle_s > IDLE_SAL) | audible | (lo > RESTART_DB)).astype(float), 51) > 0.5
    off = False
    for i in range(n):
        off = (off or not on[i]) and not restart[i]
        on[i] = on[i] and not off
    # idle evidence only keeps the gate open; never override the pitch (half-pitch trap at slow riding).
    # tracker v2 covers the idle range itself.
    return on, f0_tracked.astype(np.float32), moving


def gate_curve(on, n_out, fade_s=0.3):
    k = int(fade_s * 100)
    g = np.convolve(on.astype(np.float64), np.ones(k) / k, "same")
    return np.interp(np.arange(n_out) / SR, np.arange(len(g)) * 0.01, g).astype(np.float32)
