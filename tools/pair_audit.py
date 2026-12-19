"""Audit wind/clean pairs: activity, inter-file sameness, lag via cross-correlation, band energy."""
import numpy as np, subprocess, sys, os
D = sys.argv[1]; SR = 16000
def load(f, ch=None):
    af = [] if ch is None else ['-af', f'pan=mono|c0=c{ch}']
    a = np.frombuffer(subprocess.run(['ffmpeg','-v','error','-i',f'{D}/{f}',*af,'-ac','1','-ar',str(SR),'-f','f32le','-'],capture_output=True).stdout, np.float32)
    return a
def db(x): return 20*np.log10(np.sqrt(np.mean(x**2))+1e-12)
def active(a):
    r = np.sqrt(np.convolve(a**2, np.ones(SR)/SR, 'valid')[::SR]); return (20*np.log10(r+1e-12) > -60).mean()
def lag(a, b, start, dur=20, maxlag=0.25):
    s = int(start*SR); x = a[s:s+dur*SR]; y = b[s:s+dur*SR]
    n = 1 << (len(x)*2-1).bit_length()
    c = np.fft.irfft(np.fft.rfft(x, n) * np.conj(np.fft.rfft(y, n)), n)
    m = int(maxlag*SR); c = np.r_[c[-m:], c[:m+1]]; k = np.argmax(np.abs(c)) - m
    return k / SR * 1000, np.abs(c).max() / (np.linalg.norm(x)*np.linalg.norm(y)+1e-9)
def bands(a):
    S = np.abs(np.fft.rfft(a[:(SR*300)//2048*2048].reshape(-1, 2048) * np.hanning(2048), axis=1))**2; f = np.fft.rfftfreq(2048, 1/SR); S = S.mean(0)
    return [10*np.log10(S[(f>=lo)&(f<hi)].sum()+1e-12) for lo, hi in [(0,150),(150,500),(500,2000),(2000,8000)]]
fs = {}
for kind in ['wind', 'clean']:
    for t in ['A01', 'A02', 'A03']:
        fs[f'{kind}_{t}'] = load(f'{kind} audio_{t}.wav')
    fs[f'{kind}_A01L'] = load(f'{kind} audio_A01.wav', 0); fs[f'{kind}_A01R'] = load(f'{kind} audio_A01.wav', 1)
for k, a in fs.items():
    print(f'{k:12s} rms {db(a):6.1f} dB  active {active(a)*100:5.1f}%  bands(<150,150-500,0.5-2k,2-8k) ' + ' '.join(f'{b:5.1f}' for b in bands(a)))
print('\nidentity check (corr at lag 0, first 60 s):')
for a, b in [('wind_A01L','wind_A01R'),('wind_A02','wind_A03'),('wind_A01L','wind_A02'),('clean_A01L','clean_A01R'),('clean_A02','clean_A03'),('clean_A01L','clean_A02'),('wind_A02','clean_A02')]:
    x, y = fs[a][:SR*60], fs[b][:SR*60]; print(f'  {a} vs {b}: {np.corrcoef(x, y)[0,1]:.3f}')
print('\nwind vs clean lag (ms, + = clean later) at several points:')
for t in ['A01', 'A02', 'A03']:
    print(' ', t, [f'{l:+.1f}ms(c={c:.2f})' for l, c in (lag(fs[f"clean_{t}"], fs[f"wind_{t}"], s) for s in (60, 500, 1000, 1500, 1850))])
