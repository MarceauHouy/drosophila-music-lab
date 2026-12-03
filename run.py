"""Play sounds to the whole FlyWire brain model and read its reaction.

Examples:
  uv run python run.py bank:synthetic                 # sine waves, noise, clicks, courtship song...
  uv run python run.py bank:music --seconds 20        # public-domain music bank
  uv run python run.py ~/Musique/MonAlbum/ --rank     # import a folder of FLAC files and rank the tracks
  uv run python run.py morceau.flac --trials 5        # 5 trials (different random seeds)
Then: uv run python run.py --serve   and open http://localhost:8765/viewer/
"""
import argparse
import datetime
import hashlib
import http.server
import json
import platform
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from lab import analysis, connectome, ear, engine, stimuli

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
VIEWER = ROOT / "viewer"


def git_rev():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None


def brain_files(con):
    """Neuron positions (µm, centred) and classes for the 3D view; written once."""
    p = VIEWER / "brain.bin"
    if p.exists():
        return
    n = con.neurons
    xyz = np.stack([n.pos_x * 4e-3, n.pos_y * 4e-3, n.pos_z * 40e-3], 1).astype(np.float32)  # FAFB voxels 4x4x40 nm
    xyz = np.nan_to_num(xyz - np.nanmean(xyz, 0))
    xyz.tofile(p)
    classes = sorted(n.super_class.fillna("non annoté").unique())
    code = n.super_class.fillna("non annoté").map({c: i for i, c in enumerate(classes)}).to_numpy(np.uint8)
    code.tofile(VIEWER / "brain_class.bin")
    (VIEWER / "brain_meta.json").write_text(json.dumps({"n": con.n, "classes": classes}))


_EO = None


def _edge_order(con):
    global _EO
    if _EO is None:
        op, oq = np.argsort(con.pre, kind="stable"), np.argsort(con.post, kind="stable")
        _EO = (op, oq, con.pre[op], con.post[oq])
    return _EO


def partners(con, idx, k=6):
    """Top-k inputs and outputs (by synapse count) of each neuron in idx, from the real connectome."""
    typ = con.neurons.cell_type.fillna(con.neurons.super_class).fillna("?").to_numpy()
    out = {}
    order_pre, order_post, sp, so = _edge_order(con)
    for i in idx:
        a, b = np.searchsorted(sp, i), np.searchsorted(sp, i, "right")
        e = order_pre[a:b]
        e = e[np.argsort(-np.abs(con.signed_count[e]))[:k]]
        c, d = np.searchsorted(so, i), np.searchsorted(so, i, "right")
        f = order_post[c:d]
        f = f[np.argsort(-np.abs(con.signed_count[f]))[:k]]
        out[int(i)] = dict(
            out=[[int(con.post[j]), typ[con.post[j]], int(con.signed_count[j])] for j in e],
            inp=[[int(con.pre[j]), typ[con.pre[j]], int(con.signed_count[j])] for j in f],
        )
    return out


def clean(o):
    """JSON-safe: NaN/inf -> None (browsers reject NaN in JSON)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def bundle(con, name, m, rec, b0, info, hop, text, in_set):
    act = m["active_neurons"]
    n = con.neurons.iloc[act]
    sel = rec.trials == b0
    keep = np.isin(rec.neurons[sel], act)
    order = np.argsort(rec.steps[sel][keep], kind="stable")  # time-sorted for the viewer
    t_ms = rec.steps[sel][keep][order] * rec.dt
    nl = np.searchsorted(act, rec.neurons[sel][keep][order]).astype(np.int32)  # act is sorted
    env = (info["chan_rates"]["left"] + info["chan_rates"]["right"]) / 2
    env10 = env[:, : env.shape[1] // 10 * 10].reshape(env.shape[0], -1, 10).mean(-1)
    pt = partners(con, act)
    neurons = [dict(i=int(g), root=str(con.root_ids[g]), type=str(t) if t == t else "", cls=str(c) if c == c else "",
                    side=str(s) if s == s else "", nt=str(nt) if nt == nt else "", hop=int(hop[g]),
                    rate=round(float(m["rates"][g]), 2), ear=bool(in_set[g]), **pt[int(g)])
               for g, t, c, s, nt in zip(act, n.cell_type, n.super_class, n.side, n.top_nt)]
    series = {k: np.round(v, 2).tolist() for k, v in m["series"].items()}
    metrics = {k: v for k, v in m.items() if k not in ("series", "active_neurons", "rates")}
    return dict(name=name, text=text, duration_s=m["duration_s"], bin_ms=analysis.BIN_MS, neurons=neurons,
                spikes=dict(t=np.round(t_ms, 1).tolist(), n=nl.tolist()), series=series,
                spectro=dict(cfs=np.round(info["cfs"]).tolist(), env=np.round(env10).astype(int).tolist()),
                metrics=clean(json.loads(json.dumps(metrics, default=float))))  # only metrics can hold NaN


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("items", nargs="*", help="audio files, folders (albums), bank names, bank:music, bank:synthetic")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--start", type=float, default=0.5, help="excerpt centre as a fraction of the track")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--batch", type=int, default=8, help="simulations run together on the GPU")
    ap.add_argument("--no-normalize", action="store_true", help="keep original loudness (default: RMS -20 dBFS)")
    ap.add_argument("--rank", action="store_true", help="write a per-metric ranking of all items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--serve", action="store_true", help="serve the viewer on http://localhost:8765/viewer/")
    a = ap.parse_args()
    if a.serve:
        print("Viewer: http://localhost:8765/viewer/  (Ctrl+C to stop)")
        http.server.ThreadingHTTPServer(("127.0.0.1", 8765), partial(http.server.SimpleHTTPRequestHandler, directory=str(ROOT))).serve_forever()
    if not a.items:
        ap.error("give at least one sound (or --serve)")

    con = connectome.load()
    brain_files(con)
    items = stimuli.resolve(a.items)
    print(f"{len(items)} stimulus/i, {a.seconds:.0f} s each, {a.trials} trial(s); whole brain {con.n} neurons")
    eng, _ = engine.from_connectome(con)
    n_steps = int(a.seconds * 1000 / eng.p["dt"])

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = RUNS / f"{stamp}_{Path(a.items[0]).stem.replace(':', '-')[:40]}"
    run_dir.mkdir(parents=True)
    encoded = []
    for name, path in items:
        x = stimuli.load(path)
        y, t0 = stimuli.excerpt(x, a.seconds, a.start, normalize=not a.no_normalize)
        idx, rates, info = ear.encode(y, stimuli.FS, con)
        sub = run_dir / name
        sub.mkdir()
        sf.write(sub / "stimulus.wav", y, stimuli.FS, subtype="PCM_16")
        encoded.append(dict(name=name, path=str(path), file_sha256=stimuli.sha256(path), pcm_sha256=stimuli.pcm_hash(y),
                            excerpt_start_s=t0, idx=idx, rates=rates, info=info))
    in_idx = encoded[0]["idx"]
    in_set = np.zeros(con.n, bool)
    in_set[in_idx] = True
    hop = analysis.hops_from(con, in_idx)

    jobs = [(e, t) for e in encoded for t in range(a.trials)]
    results, t_sim = {}, 0.0
    for c in range(0, len(jobs), a.batch):
        chunk = jobs[c:c + a.batch]
        R = np.stack([e["rates"] for e, _ in chunk], axis=2)
        torch.cuda.synchronize(); t = time.time()
        rec = eng.run(n_steps, engine.Inputs(idx=in_idx, rates=R, bin_steps=10), seed=a.seed + c, batch=len(chunk))
        torch.cuda.synchronize(); t_sim += time.time() - t
        print(f"  simulated {len(chunk)} x {a.seconds:.0f} s in {time.time() - t:.0f} s")
        for e in {id(e): e for e, _ in chunk}.values():
            b = [k for k, (e2, _) in enumerate(chunk) if e2 is e]
            m = analysis.measure(rec, b, con, in_idx, e["info"], hop)
            text = analysis.narrate(e["name"], m, con.n)
            (run_dir / e["name"] / "report.md").write_text(text)
            (run_dir / e["name"] / "bundle.json").write_text(json.dumps(bundle(con, e["name"], m, rec, b[0], e["info"], hop, text, in_set), allow_nan=False))
            results[e["name"]] = {k: v for k, v in m.items() if k not in ("series", "active_neurons", "rates")}
            print(text)

    manifest = dict(
        created=stamp, git=git_rev(), command=sys.argv, python=platform.python_version(), torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0), dataset_files=con.files, model="Shiu et al. 2024 LIF, FlyWire v783 (whole brain)",
        engine_params=eng.p, ear=ear.PARAMS, seconds=a.seconds, start_frac=a.start, normalize=not a.no_normalize,
        trials=a.trials, seed=a.seed, batch=a.batch, sim_wall_s=round(t_sim, 1),
        assumptions=["[A] artificial full-band ear (lab/ear.py), not the fly antenna",
                     "[A] glutamate inhibitory, synapse count = strength (inherited from Shiu 2024)",
                     "[A] no spontaneous activity / background noise (inherited)",
                     "[D] synapse signs from predicted neurotransmitters (Eckstein 2024)"],
        stimuli=[{k: v for k, v in e.items() if k not in ("idx", "rates", "info")} for e in encoded],
        metrics=results,
    )
    manifest["id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest()[:12]
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=float, ensure_ascii=False))
    if a.rank or len(items) > 1:
        txt = analysis.rank(results)
        (run_dir / "ranking.md").write_text(txt)
        print(txt)
    index_p = RUNS / "index.json"
    index = json.loads(index_p.read_text()) if index_p.exists() else []
    index.append(dict(dir=run_dir.name, items=[e["name"] for e in encoded], seconds=a.seconds, ranking=a.rank or len(items) > 1))
    index_p.write_text(json.dumps(index, indent=1))
    print(f"\nSaved: {run_dir}\nView:  uv run python run.py --serve   ->  http://localhost:8765/viewer/")


if __name__ == "__main__":
    main()
