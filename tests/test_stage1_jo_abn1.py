"""Stage-1 acceptance test: reproduce Shiu et al. 2024 Fig. 5 on the whole v783 brain.

Published result [F]: Poisson activation of JO-CE neurons drives aBN1 (antennal grooming);
JO-F neurons, despite synapsing onto aBN1, do not. Also prints the whole-brain benchmark.
Run: uv run python tests/test_stage1_jo_abn1.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lab import connectome, engine, refs  # noqa: E402

TRIALS, STEPS = 10, 10000  # 10 trials x 1000 ms, as Shiu's 1 s trials (they used 30)


def abn1_rate(eng, con, jon_ids, rate_hz, seed):
    idx = con.index_of(jon_ids)
    rates = np.full((len(idx), 1), float(rate_hz))
    rec = eng.run(STEPS, engine.Inputs(idx=idx, rates=rates, bin_steps=STEPS), seed=seed, batch=TRIALS)
    a = con.index_of([refs.ABN1])[0]
    return (rec.neurons == a).sum() / TRIALS / (STEPS * eng.p["dt"] * 1e-3), rec


def main():
    con = connectome.load()
    t = time.time()
    eng, _ = engine.from_connectome(con)
    print(f"whole brain: {con.n} neurons, {len(con.pre)} connections; build {time.time() - t:.1f}s, "
          f"VRAM {torch.cuda.memory_allocated() / 2**20:.0f} MiB")
    rows = []
    for name, ids in [("JO-CE", refs.JON_CE), ("JO-F", refs.JON_F)]:
        for hz in (20, 100, 220):
            torch.cuda.synchronize(); t = time.time()
            r, rec = abn1_rate(eng, con, ids, hz, seed=hz)
            torch.cuda.synchronize(); el = time.time() - t
            rows.append((name, hz, r))
            print(f"{name:5s} {hz:3d} Hz -> aBN1 {r:6.1f} Hz | {TRIALS}x1 s simulated in {el:.1f}s "
                  f"({el / TRIALS:.2f} s per simulated second per trial), {len(rec.steps)} spikes")
    ce = {hz: r for n, hz, r in rows if n == "JO-CE"}
    f = {hz: r for n, hz, r in rows if n == "JO-F"}
    assert ce[220] > 10 and ce[220] > ce[20], "JO-CE should drive aBN1, increasing with input rate"
    assert f[220] < 0.2 * ce[220], "JO-F should not drive aBN1 (Shiu 2024)"
    print("PASS: qualitative match to Shiu et al. 2024 Fig. 5")


if __name__ == "__main__":
    main()
