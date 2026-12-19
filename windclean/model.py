"""STFT-domain wind -> clean-mic translator.

Compressed complex spectrum in (|X|^0.3 with input phase), conv encoder that
downsamples frequency 1024 -> 256 -> 64 -> 16, 2-layer BiGRU along time at the
bottleneck (non-causal: whole files are processed offline), decoder with skips.
Output Y = M * X + R in the compressed domain: a complex mask (boost up to 4x)
plus an additive residual, so missing exhaust can be added, not only wind removed.
"""
import torch
import torch.nn as nn

N_FFT, HOP, COMP = 2048, 480, 0.3


class Stage(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.down = nn.Sequential(nn.Conv2d(cin, cout, (3, 8), (1, 4), (1, 2)),
                                  nn.GroupNorm(4, cout), nn.PReLU(cout))
        self.res = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1), nn.GroupNorm(4, cout), nn.PReLU(cout))

    def forward(self, x):
        x = self.down(x)
        return x + self.res(x)


class UpStage(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.fuse = nn.Sequential(nn.Conv2d(2 * cin, cin, 3, 1, 1), nn.GroupNorm(4, cin), nn.PReLU(cin))
        self.up = nn.Sequential(nn.ConvTranspose2d(cin, cout, (3, 8), (1, 4), (1, 2)),
                                nn.GroupNorm(4, cout) if cout >= 4 else nn.Identity(),
                                nn.PReLU(cout) if cout >= 4 else nn.Identity())

    def forward(self, x, skip):
        return self.up(self.fuse(torch.cat([x, skip], 1)))


class WindClean(nn.Module):
    def __init__(self, ch=(16, 32, 64), hidden=256):
        super().__init__()
        self.register_buffer("window", torch.hann_window(N_FFT), persistent=False)
        self.inp = nn.Sequential(nn.Conv2d(3, ch[0] // 2, 3, 1, 1), nn.PReLU(ch[0] // 2))
        self.enc = nn.ModuleList([Stage(ch[0] // 2, ch[0]), Stage(ch[0], ch[1]), Stage(ch[1], ch[2])])
        feat = ch[2] * 16
        self.proj_in = nn.Linear(feat, hidden)
        self.rnn = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True)
        self.proj_out = nn.Linear(2 * hidden, feat)
        self.dec = nn.ModuleList([UpStage(ch[2], ch[1]), UpStage(ch[1], ch[0]), UpStage(ch[0], ch[0] // 2)])
        self.head = nn.Conv2d(ch[0] // 2, 4, 3, 1, 1)

    def stft(self, wav):
        return torch.stft(wav, N_FFT, HOP, window=self.window, return_complex=True)  # B, F, T

    def istft(self, spec, length):
        return torch.istft(spec, N_FFT, HOP, window=self.window, length=length)

    def forward(self, wav):
        """wav: (B, N) at 48 kHz, level-normalised. Returns (wav_out, compressed_mag_out)."""
        X = self.stft(wav.float())[:, :1024]  # drop Nyquist bin
        mag = X.abs().clamp_min(1e-8)
        Xc = mag ** COMP * (X / mag)  # compressed, input phase
        h = torch.stack([Xc.real, Xc.imag, mag ** COMP], 1).transpose(2, 3)  # B, 3, T, F
        h = self.inp(h)
        skips = []
        for e in self.enc:
            h = e(h)
            skips.append(h)  # 256, 64, 16 freq bins
        B, C, T, F = h.shape
        z = self.proj_in(h.permute(0, 2, 1, 3).reshape(B, T, C * F))
        z, _ = self.rnn(z)
        h = h + self.proj_out(z).reshape(B, T, C, F).permute(0, 2, 1, 3)
        for d, s in zip(self.dec, reversed(skips)):
            h = d(h, s)
        out = self.head(h).float().transpose(2, 3)  # B, 4, F, T
        m = torch.complex(out[:, 0], out[:, 1])
        m = m * (4 * torch.tanh(m.abs() / 4) / m.abs().clamp_min(1e-6))  # |mask| <= 4
        Yc = m * Xc + torch.complex(out[:, 2], out[:, 3])
        ymag_c = Yc.abs().clamp_min(1e-8)
        Y = ymag_c ** (1 / COMP) * (Yc / ymag_c)
        Y = torch.cat([Y, torch.zeros_like(Y[:, :1])], 1)  # restore Nyquist bin
        return self.istft(Y, wav.shape[-1]), ymag_c
