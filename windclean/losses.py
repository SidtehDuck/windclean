"""Magnitude-only losses/metrics. The two mics sit at different points on the
bike, so their phase relation is meaningless above a few hundred Hz; a phase
loss would only push the model towards muffled output."""
import torch

RESOLUTIONS = (512, 1024, 2048, 4096)
BANDS = ((20, 150), (150, 500), (500, 2000), (2000, 8000), (8000, 20000))


def _mag(x, n_fft):
    w = torch.hann_window(n_fft, device=x.device)
    return torch.stft(x.float(), n_fft, n_fft // 4, window=w, return_complex=True).abs().clamp_min(1e-7)


def mrstft(y, t):
    """Multi-resolution STFT loss: spectral convergence + log-magnitude L1."""
    total = 0.0
    for n in RESOLUTIONS:
        Y, T = _mag(y, n), _mag(t, n)
        sc = torch.linalg.norm(Y - T, dim=(-2, -1)) / torch.linalg.norm(T, dim=(-2, -1))
        total = total + sc.mean() + (Y.log() - T.log()).abs().mean()
    return total / len(RESOLUTIONS)


def compressed_mag_mse(ymag_c, t, n_fft=2048, hop=480, comp=0.3):
    w = torch.hann_window(n_fft, device=t.device)
    T = torch.stft(t.float(), n_fft, hop, window=w, return_complex=True)[:, :1024].abs()
    return torch.mean((ymag_c - T.clamp_min(1e-8) ** comp) ** 2)


@torch.no_grad()
def metrics(y, t, sr=48000):
    """Eval metrics on (1, N) tensors: mrstft, log-spectral distance (dB), per-band energy error (dB)."""
    Y, T = _mag(y, 2048) ** 2, _mag(t, 2048) ** 2
    lsd = torch.sqrt(((10 * torch.log10(Y) - 10 * torch.log10(T)) ** 2).mean(-2)).mean().item()
    f = torch.linspace(0, sr / 2, Y.shape[-2], device=y.device)
    bands = {}
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        bands[f"{lo}-{hi}"] = (10 * torch.log10(Y[..., m, :].sum() / T[..., m, :].sum())).item()
    return {"mrstft": mrstft(y, t).item(), "lsd_db": lsd, **{f"band_err_{k}": v for k, v in bands.items()}}
