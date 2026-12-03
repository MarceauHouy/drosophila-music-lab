"""Stimulus bank (synthetic + public-domain music) and audio import, with hashes for traceability."""
import hashlib
import json
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from .ear import pink_noise

ROOT = Path(__file__).resolve().parent.parent
BANK = ROOT / "data" / "bank"
FS = 44100
AUDIO_EXT = {".flac", ".wav", ".mp3", ".ogg", ".oga", ".aiff", ".aif", ".m4a", ".opus"}

# Public-domain recordings, licence read on each Wikimedia Commons file page (2026-12-03).
# Caveat to keep in mind when comparing: most are 1909-1925 acoustic recordings, i.e. little energy
# above ~5 kHz and surface noise. That is a recording-technology confound, not a genre property.
PD_MUSIC = {
    "blues_mamie_smith_crazy_blues": ("https://upload.wikimedia.org/wikipedia/commons/d/dc/Mamie_Smith%2C_Crazy_Blues.ogg", "Public domain (US, pre-1926 recording)"),
    "jazz_odjb_tiger_rag": ("https://upload.wikimedia.org/wikipedia/commons/e/ea/Tiger_Rag_ODJB.ogg", "Public domain (US, pre-1926 recording)"),
    "band_victor_memphis_blues": ("https://upload.wikimedia.org/wikipedia/commons/9/9f/Victor_Military_Band-The_Memphis_Blues.ogg", "Public domain (PD-US-record-expired)"),
    "jazz_odjb_livery_stable_blues": ("https://upload.wikimedia.org/wikipedia/commons/1/19/Original_Dixieland_Jass_Band_-_Livery_Stable_Blues_%281917%29_with_hiss_reduction.ogg", "Public domain (US, pre-1926 recording)"),
    "blues_bessie_smith_downhearted": ("https://upload.wikimedia.org/wikipedia/commons/2/27/Bessie_Smith_-_Downhearted_Blues_%281923%29.ogg", "Public Domain Mark 1.0"),
    "choir_fisk_swing_low": ("https://upload.wikimedia.org/wikipedia/commons/6/6b/Swing_Low%2C_Sweet_Chariot_-_Fisk_Jubilee_Singers.ogg", "Public domain (PD-US-record-expired)"),
    "ragtime_joplin_pleasant_moments": ("https://upload.wikimedia.org/wikipedia/commons/9/9a/Pleasant_Moments_Piano_Roll.ogg", "Public domain (US)"),
    "piano_mozart_sonata14": ("https://upload.wikimedia.org/wikipedia/commons/8/86/Mozart_-_Piano_Sonata_No._14.ogg", "CC0 1.0 (performance), PD composition"),
    "orchestra_stokowski_capriccio": ("https://upload.wikimedia.org/wikipedia/commons/7/79/Hmv-db6005-6949a.ogg", "Public Domain Mark 1.0"),
    "orchestra_beethoven_pastoral_iii": ("https://upload.wikimedia.org/wikipedia/commons/b/ba/Ludwig_van_Beethoven_-_symphony_no._6_in_f_major_%27pastoral%27%2C_op._68_-_iii._allegro.ogg", "Public domain (Musopen)"),
    "march_sousa_stars_stripes": ("https://upload.wikimedia.org/wikipedia/commons/9/90/Sousa%27s_Band_-_Stars_and_Stripes_Forever.ogg", "Public domain (US, pre-1926 recording)"),
}


def _synth(name, dur=20.0):
    t = np.arange(int(dur * FS)) / FS
    rng = np.random.default_rng(0)
    if name == "silence":
        x = np.zeros_like(t)
    elif name.startswith("sine_"):
        x = np.sin(2 * np.pi * float(name[5:]) * t)
    elif name == "sweep_20_20k":
        x = np.sin(2 * np.pi * 20 * dur / np.log(1000) * (1000 ** (t / dur) - 1))
    elif name == "white_noise":
        x = rng.standard_normal(len(t))
    elif name == "pink_noise":
        x = pink_noise(len(t), FS, seed=0)
    elif name == "clicks_120bpm":
        x = np.zeros_like(t)
        for s in np.arange(0, dur, 0.5):
            i = int(s * FS); x[i:i + 44] = np.hanning(44)
    elif name == "am_440_4hz":
        x = np.sin(2 * np.pi * 440 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
    elif name == "fly_courtship_song":  # [F] pulse song IPI ~35 ms, carrier ~250 Hz; sine song ~150 Hz
        x = np.zeros_like(t)
        pulse = np.sin(2 * np.pi * 250 * np.arange(int(0.008 * FS)) / FS) * np.hanning(int(0.008 * FS))
        for s0 in np.arange(0, dur, 4.0):  # 2 s pulse train, then 2 s sine song
            for s in np.arange(s0, min(s0 + 2, dur), 0.035):
                i = int(s * FS); x[i:i + len(pulse)] += pulse[: len(x) - i]
            m = (t >= s0 + 2) & (t < s0 + 4)
            x[m] = 0.5 * np.sin(2 * np.pi * 150 * t[m])
    else:
        raise KeyError(name)
    if np.abs(x).max() > 0:
        x = x / np.sqrt(np.mean(x ** 2)) * 10 ** (-20 / 20)
    return np.repeat(x[:, None], 2, axis=1).astype(np.float32)


SYNTH = ["silence", "sine_100", "sine_440", "sine_1000", "sine_4000", "sweep_20_20k", "white_noise",
         "pink_noise", "clicks_120bpm", "am_440_4hz", "fly_courtship_song"]


def ensure_bank(download=True):
    """Write synthetic stimuli and fetch PD music once; returns {name: path}. Manifest in bank.json."""
    BANK.mkdir(parents=True, exist_ok=True)
    manifest_p = BANK / "bank.json"
    manifest = json.loads(manifest_p.read_text()) if manifest_p.exists() else {}
    for name in SYNTH:
        p = BANK / "synthetic" / f"{name}.wav"
        if not p.exists():
            p.parent.mkdir(exist_ok=True)
            sf.write(p, _synth(name), FS, subtype="FLOAT")
        manifest.setdefault(name, {"path": str(p.relative_to(ROOT)), "licence": "generated (this project)",
                                   "sha256": sha256(p)})
    if download:
        for name, (url, lic) in PD_MUSIC.items():
            p = BANK / "music" / f"{name}.ogg"
            if not p.exists() and not _download(url, p):
                print(f"[bank] skipped {name}: download failed (retry later)")
                continue
            manifest.setdefault(name, {"path": str(p.relative_to(ROOT)), "licence": lic, "source": url,
                                       "sha256": sha256(p)})
    manifest_p.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    return {k: ROOT / v["path"] for k, v in manifest.items()}


def _download(url, p, tries=4):
    import time
    p.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "drosophila-music-lab/0.1 (personal research; python-urllib)"})
    for i in range(tries):
        try:
            time.sleep(3)  # Wikimedia rate limit
            with urllib.request.urlopen(req, timeout=120) as r:
                tmp = p.with_suffix(".part")
                tmp.write_bytes(r.read())
                tmp.rename(p)
                return True
        except urllib.error.HTTPError as e:
            if e.code != 429:
                return False
            time.sleep(int(e.headers.get("Retry-After") or 10 * (i + 1)))
        except OSError:
            time.sleep(5)
    return False


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    """Any audio file -> float32 stereo (n, 2) at 44.1 kHz. ffmpeg decodes what libsndfile cannot."""
    path = Path(path)
    try:
        x, fs = sf.read(path, dtype="float32", always_2d=True)
    except Exception:
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(FS), "-"],
                             capture_output=True, check=True).stdout
        x, fs = np.frombuffer(raw, np.float32).reshape(-1, 2), FS
    if x.shape[1] == 1:
        x = np.repeat(x, 2, axis=1)
    x = x[:, :2]
    if fs != FS:
        from scipy.signal import resample_poly
        g = np.gcd(int(fs), FS)
        x = resample_poly(x, FS // g, int(fs) // g, axis=0).astype(np.float32)
    return x


def excerpt(x, seconds, start_frac=0.5, normalize=True):
    """Fixed-length excerpt centred at start_frac of the track, 10 ms ramps, RMS -20 dBFS (loudness control)."""
    n = int(seconds * FS)
    if len(x) < n:
        x = np.pad(x, ((0, n - len(x)), (0, 0)))
    s = int(np.clip(start_frac * len(x) - n / 2, 0, len(x) - n))
    y = x[s:s + n].copy()
    ramp = np.linspace(0, 1, int(0.01 * FS))[:, None]
    y[: len(ramp)] *= ramp
    y[-len(ramp):] *= ramp[::-1]
    rms = np.sqrt(np.mean(y ** 2))
    if normalize and rms > 1e-6:
        y *= 10 ** (-20 / 20) / rms
    return np.clip(y, -1, 1).astype(np.float32), s / FS


def pcm_hash(y):
    return hashlib.sha256(np.ascontiguousarray(y).tobytes()).hexdigest()


def resolve(items):
    """Bank names, files or folders (an album) -> [(name, path)]."""
    bank = None
    out = []
    for it in items:
        p = Path(it).expanduser()
        if p.is_dir():
            out += [(f.stem, f) for f in sorted(p.iterdir()) if f.suffix.lower() in AUDIO_EXT]
        elif p.is_file():
            out.append((p.stem, p))
        else:
            bank = bank or ensure_bank()
            if it == "bank:music":
                out += [(k, v) for k, v in bank.items() if k in PD_MUSIC]
            elif it == "bank:synthetic":
                out += [(k, v) for k, v in bank.items() if k in SYNTH]
            elif it in bank:
                out.append((it, bank[it]))
            else:
                raise FileNotFoundError(f"{it}: not a file, folder or bank name ({', '.join(bank)})")
    return out
