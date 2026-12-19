"""Real pair: wind A01 (L) vs clean A02. Lag over time (waveform + envelope xcorr), per-band coherence, silence gaps."""
import numpy as np, subprocess, sys
D = sys.argv[1]; SR = 16000
def load(f, ch=0):
    return np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f'{D}/{f}','-af',f'pan=mono|c0=c{ch}','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout, np.float32)
w = load('wind audio_A01.wav'); c = load('clean audio_A02.wav')
def xc(x, y, maxlag):
    n = 1 << (len(x)*2).bit_length(); r = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)
    r = np.r_[r[-maxlag:], r[:maxlag+1]]; k = np.argmax(np.abs(r)); return k - maxlag, np.abs(r[k]) / (np.linalg.norm(x)*np.linalg.norm(y)+1e-9)
print('t(s)   wave-lag(ms) corr | env-lag(ms) corr')
for t in range(30, int(len(w)/SR) - 30, 150):
    s = t*SR; x, y = c[s:s+10*SR], w[s:s+10*SR]
    k1, r1 = xc(x, y, int(0.3*SR))
    ex = np.abs(x).reshape(-1, 16).mean(1); ey = np.abs(y).reshape(-1, 16).mean(1)   # 1 ms envelope
    k2, r2 = xc(ex - ex.mean(), ey - ey.mean(), 300)
    print(f'{t:5d}  {k1/SR*1000:+8.2f}  {r1:.2f} | {k2:+6.0f}  {r2:.2f}')
# magnitude-squared coherence at the best global lag
k, _ = xc(c[60*SR:120*SR], w[60*SR:120*SR], int(0.3*SR)); y = np.roll(w, k)
N = 2048; seg = len(c) // N; X = np.fft.rfft(c[:seg*N].reshape(seg, N)*np.hanning(N), axis=1); Y = np.fft.rfft(y[:seg*N].reshape(seg, N)*np.hanning(N), axis=1)
coh = np.abs((X*np.conj(Y)).mean(0))**2 / ((np.abs(X)**2).mean(0)*(np.abs(Y)**2).mean(0)); f = np.fft.rfftfreq(N, 1/SR)
print(f'\nglobal lag {k/SR*1000:+.2f} ms; coherence by band:')
for lo, hi in [(20,80),(80,150),(150,300),(300,600),(600,1200),(1200,2500),(2500,5000),(5000,8000)]:
    print(f'  {lo:5d}-{hi:<5d} Hz  {coh[(f>=lo)&(f<hi)].mean():.2f}')
for name, a in [('wind', w), ('clean', c)]:
    r = 20*np.log10(np.sqrt((a[:len(a)//SR*SR].reshape(-1, SR)**2).mean(1))+1e-12)
    print(f'{name}: seconds below -60 dB: {(r < -60).sum()} of {len(r)}')
