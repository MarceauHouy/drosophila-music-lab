"""Full-band tonotopic artificial ear (`fullband_tonotopic`), the default encoder (ASSESSMENT §3.2b).

[A] This ear is an INVENTION, like a cochlear implant fitted to a fly. The central brain is real
connectome; the ear is not the fly's antenna. Every number below is a declared assumption:

- 64 band-pass channels, ERB-spaced from 20 Hz to min(20 kHz, 0.45 fs) (nothing filtered out)
- per channel: rectified envelope, low-passed at 150 Hz, sampled at 1 kHz
- per-channel calibration on deterministic pink noise at -20 dBFS: that level maps to 70 % of r_max,
  with a 50 dB dynamic range (cochlear-implant style T/C levels)
- slow divisive adaptation (time constant 200 ms, strength 0.5)
- r_max = 220 Hz, the top of the JON input range validated by Shiu et al. 2024 [F]
- channels mapped low -> high onto vibration-sensitive JONs ordered JO-B, JO-D, JO-A [F: B low /
  A high, Kamikouchi 2009, Patella & Wilson 2018; D in the middle and within-type order: A]
- left audio channel -> left antenna JONs, right -> right. JO-C/E/F (gravity, wind, grooming) get nothing.
"""
from dataclasses import dataclass

import numpy as np
from scipy import signal

N_CH, F_LO, F_HI = 64, 20.0, 20000.0
ENV_FS = 1000  # Hz, rate bins of 1 ms = 10 engine steps
R_MAX, DYN_DB, CAL_FRAC = 220.0, 50.0, 0.7
ADAPT_TAU, ADAPT_K = 0.2, 0.5
VIBRATION_ORDER = ("JO-B", "JO-D", "JO-A")  # low -> high frequency
PARAMS = dict(encoder="fullband_tonotopic", n_ch=N_CH, f_lo=F_LO, f_hi=F_HI, env_fs=ENV_FS, r_max=R_MAX,
              dyn_db=DYN_DB, cal_frac=CAL_FRAC, adapt_tau=ADAPT_TAU, adapt_k=ADAPT_K, order=VIBRATION_ORDER)


def erb_space(lo, hi, n):
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)  # Glasberg & Moore 1990
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437
    return inv(np.linspace(erb(lo), erb(hi), n))


@dataclass
class Ear:
    fs: int
    cfs: np.ndarray
    sos: list
    cal_db: np.ndarray  # pink-noise level per channel (dB)

    @classmethod
    def make(cls, fs):
        cfs = erb_space(F_LO, min(F_HI, 0.45 * fs), N_CH)
        bw = 24.7 * (4.37 * cfs / 1000 + 1)  # ERB bandwidth
        sos = [signal.butter(2, [max(f - b / 2, 5.0), min(f + b / 2, 0.49 * fs)], "bandpass", fs=fs, output="sos")
               for f, b in zip(cfs, bw)]
        ear = cls(fs, cfs, sos, np.zeros(N_CH))
        ear.cal_db = ear._env_db(pink_noise(10 * fs, fs, seed=0) * 10 ** (-20 / 20)).mean(axis=1)
        return ear

    def _env_db(self, x):
        lp = signal.butter(4, 150, fs=self.fs, output="sos")
        step = self.fs // ENV_FS if self.fs % ENV_FS == 0 else None
        out = []
        for sos in self.sos:
            e = signal.sosfilt(lp, np.abs(signal.sosfilt(sos, x)))
            e = e[::step] if step else signal.resample_poly(e, ENV_FS, self.fs)
            out.append(20 * np.log10(np.maximum(e, 1e-9)))
        return np.array(out)  # (N_CH, T)

    def rates(self, x):
        """Mono signal -> (N_CH, T) firing rates in Hz at 1 kHz."""
        rel = (self._env_db(x) - self.cal_db[:, None]) / DYN_DB + CAL_FRAC
        r = R_MAX * np.clip(rel, 0, 1)
        a = signal.lfilter([1 - np.exp(-1 / (ADAPT_TAU * ENV_FS))], [1, -np.exp(-1 / (ADAPT_TAU * ENV_FS))], r, axis=1)
        return np.maximum(r * (1 - ADAPT_K * a / R_MAX), 0)


def pink_noise(n, fs, seed):
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    x = np.fft.irfft(spec, n)
    return x / np.sqrt(np.mean(x ** 2))


def jon_map(con):
    """Vibration JONs per side, ordered low -> high frequency, and their channel numbers."""
    out = {}
    for side in ("left", "right"):
        idx = np.concatenate([np.sort(con.of_type(t, side)) for t in VIBRATION_ORDER])
        ch = (np.arange(len(idx)) * N_CH // len(idx)).astype(int)
        out[side] = (idx, ch)
    return out


def encode(x, fs, con):
    """Stereo signal (n, 2) -> (jon model indices, rates (n_jon, T) Hz, info for viewer/manifest)."""
    ear = Ear.make(fs)
    m = jon_map(con)
    idx, rows, chan_rates = [], [], {}
    for c, side in enumerate(("left", "right")):
        r = ear.rates(x[:, c])
        chan_rates[side] = r
        jidx, ch = m[side]
        idx.append(jidx)
        rows.append(r[ch])
    info = dict(cfs=ear.cfs, chan_rates=chan_rates, jon_channel={s: m[s][1] for s in m}, n_jon=sum(len(i) for i in idx))
    return np.concatenate(idx), np.concatenate(rows).astype(np.float32), info


if __name__ == "__main__":  # self-check: a pure tone must drive the JONs of its own channel most
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from lab import connectome
    fs, con = 44100, connectome.load()
    for f0 in (100, 1000, 8000):
        t = np.arange(2 * fs) / fs
        x = np.repeat((0.1 * np.sin(2 * np.pi * f0 * t))[:, None], 2, axis=1)
        idx, r, info = encode(x, fs, con)
        best = info["cfs"][np.argmax(info["chan_rates"]["left"].mean(axis=1))]
        print(f"tone {f0} Hz -> most driven channel cf {best:.0f} Hz; {info['n_jon']} JONs; mean rate {r.mean():.1f} Hz")
        assert abs(np.log2(best / f0)) < 0.5
    print("PASS")
