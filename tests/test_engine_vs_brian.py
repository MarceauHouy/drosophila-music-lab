"""The GPU engine must reproduce the Brian2 reference model (Shiu et al. equations) spike for spike.

Subnetwork: Shiu's 69 left JO-CE neurons + neurons up to 2 hops downstream (>=5 synapses), the
real induced connectome subgraph. Identical input spike times are given to both simulators.
Run: uv run python tests/test_engine_vs_brian.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lab import connectome, engine, refs  # noqa: E402

T_STEPS = 3000  # 300 ms
RATE_HZ = 150


def subnetwork(con):
    jon = con.index_of(refs.JON_CE)
    strong = np.abs(con.signed_count) >= 5
    hop1 = np.unique(con.post[strong & np.isin(con.pre, jon)])
    hop2 = np.unique(con.post[strong & np.isin(con.pre, hop1)])
    return jon, np.unique(np.concatenate([jon, hop1, hop2]))


def brian_ref(n, pre, post, sc, in_idx, events, p):
    import brian2 as b2
    from brian2 import mV, ms
    b2.prefs.codegen.target = "numpy"
    b2.start_scope()
    b2.defaultclock.dt = p["dt"] * ms
    ns = dict(v_0=p["v_0"] * mV, v_rst=p["v_rst"] * mV, v_th=p["v_th"] * mV, t_mbr=p["t_mbr"] * ms, tau=p["tau"] * ms)
    neu = b2.NeuronGroup(n, """dv/dt = (v_0 - v + g) / t_mbr : volt (unless refractory)
                              dg/dt = -g / tau : volt (unless refractory)
                              rfc : second""",
                         method="linear", threshold="v > v_th", reset="v = v_rst; g = 0*mV",
                         refractory="rfc", namespace=ns)
    neu.v = ns["v_0"]
    neu.g = 0 * mV
    neu.rfc = p["t_rfc"] * ms
    neu.rfc[in_idx] = 0 * ms
    syn = b2.Synapses(neu, neu, "w : volt", on_pre="g += w", delay=p["t_dly"] * ms)
    syn.connect(i=pre, j=post)
    syn.w = sc * p["w_syn"] * mV
    k, j = np.nonzero(events)
    gen = b2.SpikeGeneratorGroup(len(in_idx), j, k * p["dt"] * ms)
    inp = b2.Synapses(gen, neu, on_pre=f"v += {p['w_syn'] * p['f_poi']}*mV")
    inp.connect(i=np.arange(len(in_idx)), j=in_idx)
    mon = b2.SpikeMonitor(neu)
    net = b2.Network(neu, syn, gen, inp, mon)
    net.run(T_STEPS * p["dt"] * ms)
    steps = np.round(np.asarray(mon.t / ms) / p["dt"]).astype(int)
    return set(zip(steps.tolist(), np.asarray(mon.i).tolist()))


def main():
    con = connectome.load()
    jon, keep = subnetwork(con)
    eng, keep = engine.from_connectome(con, keep, dtype=torch.float64)
    remap = {g: l for l, g in enumerate(keep)}
    in_idx = np.array([remap[g] for g in jon])
    rng = np.random.default_rng(1)
    events = rng.random((T_STEPS, len(in_idx))) < RATE_HZ * eng.p["dt"] * 1e-3
    rec = eng.run(T_STEPS, engine.Inputs(idx=in_idx, events=events))
    gpu = set(zip(rec.steps.tolist(), rec.neurons.tolist()))

    pre, post, sc = eng.edges()
    ref = brian_ref(eng.n, pre, post, sc, in_idx, events, eng.p)

    both = len(gpu & ref)
    print(f"subnetwork {eng.n} neurons, {len(pre)} connections; spikes brian2={len(ref)} gpu={len(gpu)} common={both}")
    match = both / max(len(ref | gpu), 1)
    print(f"spike agreement (Jaccard): {match:.6f}")
    assert len(ref) > 100, "too few spikes for a meaningful test"
    assert match > 0.999, "GPU engine diverges from Brian2 reference"
    print("PASS")


if __name__ == "__main__":
    main()
