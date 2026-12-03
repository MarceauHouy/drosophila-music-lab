"""GPU leaky integrate-and-fire engine reproducing the equations of Shiu et al. 2024 (model.py).

    dv/dt = (v_0 - v + g) / t_mbr   (unless refractory)
    dg/dt = -g / tau                (unless refractory)
    spike: v > v_th  ->  v = v_rst, g = 0 ; synaptic effect g += w after t_dly

Per-step order follows Brian2's default schedule (groups -> thresholds -> synapses -> resets),
so the engine can be checked spike-for-spike against Brian2 (tests/test_engine_vs_brian.py).

Speed trick, exact rather than approximate: with a uniform delay D, the input arriving during the
next D steps depends only on spikes from the previous D steps, so propagation is one sparse x dense
product per D steps instead of one per step.
"""
from dataclasses import dataclass, field

import numpy as np
import torch

PARAMS = dict(  # [F] Shiu et al. 2024 model.py default_params; dt = Brian2 default
    v_0=-52.0, v_rst=-52.0, v_th=-45.0,  # mV
    t_mbr=20.0, tau=5.0, t_rfc=2.2, t_dly=1.8, dt=0.1,  # ms
    w_syn=0.275, f_poi=250.0,  # mV per synapse; Poisson kick = w_syn * f_poi
)


@dataclass
class Inputs:
    """External drive on input neurons: Poisson kicks of w_syn*f_poi on v (as Brian2 PoissonInput).

    Give either `rates` in Hz with `bin_steps` steps per bin, shaped (n_in, n_bins) for the same drive
    in every trial or (n_in, n_bins, B) for one stimulus per batch element; or explicit `events`
    (n_steps, n_in) bool for validation.
    """
    idx: np.ndarray
    rates: np.ndarray | None = None
    bin_steps: int = 10
    events: np.ndarray | None = None


@dataclass
class Recording:
    steps: np.ndarray        # (S,) int32 spike time step
    neurons: np.ndarray      # (S,) int32 model index
    trials: np.ndarray       # (S,) int16 batch index
    n_steps: int
    dt: float
    probe_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    probe_v: np.ndarray | None = None  # (n_steps, n_probe, B) mV


class Engine:
    def __init__(self, n, pre, post, signed_count, params=None, device="cuda", dtype=torch.float32):
        self.p = {**PARAMS, **(params or {})}
        p = self.p
        self.n, self.device, self.dtype = n, device, dtype
        # Outgoing synapses grouped by presynaptic neuron (CSR over pre), so that each step only
        # touches the synapses of neurons that actually spiked (event-driven propagation).
        pre = np.asarray(pre, np.int64)
        order = np.argsort(pre, kind="stable")
        self.crow = torch.as_tensor(np.concatenate([[0], np.cumsum(np.bincount(pre, minlength=n))]), device=device)
        self.col = torch.as_tensor(np.asarray(post, np.int64)[order], device=device)
        self.val = torch.as_tensor(np.asarray(signed_count)[order] * p["w_syn"], dtype=dtype, device=device)
        self.D = int(round(p["t_dly"] / p["dt"]))
        self.rfc_steps = int(round(p["t_rfc"] / p["dt"]))
        self.em = float(np.exp(-p["dt"] / p["t_mbr"]))
        self.eg = float(np.exp(-p["dt"] / p["tau"]))
        self.A = p["tau"] / (p["tau"] - p["t_mbr"])  # exact solution of the linear (v, g) system

    @torch.no_grad()
    def run(self, n_steps, inputs: Inputs | None = None, seed=0, batch=1, probes=None, silence=None):
        p, N, B, D, dev, dt_ = self.p, self.n, batch, self.D, self.device, self.dtype
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        v = torch.full((N, B), p["v_0"], device=dev, dtype=dt_)
        g = torch.zeros((N, B), device=dev, dtype=dt_)
        last = torch.full((N, B), -10**9, device=dev, dtype=torch.int64)
        rfc = torch.full((N, 1), self.rfc_steps, device=dev, dtype=torch.int64)
        val = self.val
        if silence is not None and len(silence):  # zero all outgoing synapses of silenced neurons
            keep = torch.ones(N, device=dev, dtype=dt_)
            keep[torch.as_tensor(silence, device=dev)] = 0
            npre = self.crow[1:] - self.crow[:-1]
            val = val * torch.repeat_interleave(keep, npre)

        if inputs is not None:
            in_idx = torch.as_tensor(inputs.idx, device=dev, dtype=torch.int64)
            rfc[in_idx] = 0  # Shiu: no refractory period for Poisson targets
            kick = p["w_syn"] * p["f_poi"]
            rates = None if inputs.rates is None else torch.as_tensor(inputs.rates, device=dev, dtype=dt_) * (p["dt"] * 1e-3)
            events = None if inputs.events is None else torch.as_tensor(inputs.events, device=dev)

        probe_idx = torch.as_tensor(probes if probes is not None else [], device=dev, dtype=torch.int64)
        probe_v = torch.empty((n_steps, len(probe_idx), B), device=dev, dtype=dt_) if len(probe_idx) else None

        prev = torch.zeros((0, 3), device=dev, dtype=torch.int64)  # spikes of previous chunk: neuron, j, trial
        spikes = []
        A, em, eg = self.A, self.em, self.eg
        for c0 in range(0, n_steps, D):
            I = self._propagate(prev, val, N, D, B)
            S_cur = torch.zeros((N, D, B), device=dev, dtype=torch.bool)
            for j in range(min(D, n_steps - c0)):
                k = c0 + j
                nr = (k - last) >= rfc
                u = v - p["v_0"]
                v = torch.where(nr, p["v_0"] + (u - A * g) * em + A * g * eg, v)
                g = torch.where(nr, g * eg, g)
                spk = (v > p["v_th"]) & nr
                # Brian2 semantics (verified empirically, tests/): increments arriving while a neuron
                # is refractory are discarded for '(unless refractory)' variables.
                g = g + I[:, j] * nr
                if inputs is not None:
                    if events is not None:
                        ev = events[k].to(dt_)[:, None].expand(-1, B)
                    else:
                        r = rates[:, min(k // inputs.bin_steps, rates.shape[1] - 1)]  # (n_in,) or (n_in, B)
                        ev = (torch.rand((len(in_idx), B), generator=gen, device=dev, dtype=dt_)
                              < (r if r.dim() == 2 else r[:, None])).to(dt_)
                    v = v.index_add(0, in_idx, ev * kick * nr[in_idx])
                v = torch.where(spk, p["v_rst"], v)
                g = torch.where(spk, 0.0, g)
                last = torch.where(spk, k, last)
                S_cur[:, j] = spk
                if probe_v is not None:
                    probe_v[k] = v[probe_idx]
            prev = S_cur.nonzero()  # (n, 3): neuron, j, trial
            if len(prev):
                spikes.append(prev + torch.tensor([0, c0, 0], device=dev))
        nz = torch.cat(spikes).cpu().numpy() if spikes else np.zeros((0, 3), np.int64)
        return Recording(
            steps=nz[:, 1].astype(np.int32), neurons=nz[:, 0].astype(np.int32), trials=nz[:, 2].astype(np.int16),
            n_steps=n_steps, dt=p["dt"], probe_idx=probe_idx.cpu().numpy(),
            probe_v=None if probe_v is None else probe_v.cpu().numpy(),
        )

    def _propagate(self, sp, val, N, D, B):
        """Input arriving over the next D steps, from the previous chunk's spikes (neuron, j, trial)."""
        I = torch.zeros(N * D * B, device=self.device, dtype=self.dtype)
        if len(sp) == 0:
            return I.view(N, D, B)
        start, deg = self.crow[sp[:, 0]], self.crow[sp[:, 0] + 1] - self.crow[sp[:, 0]]
        rep = torch.repeat_interleave(torch.arange(len(sp), device=self.device), deg)
        if len(rep) == 0:
            return I.view(N, D, B)
        first = torch.cumsum(deg, 0) - deg
        e = start[rep] + torch.arange(len(rep), device=self.device) - first[rep]
        I.index_add_(0, (self.col[e] * D + sp[rep, 1]) * B + sp[rep, 2], val[e])
        return I.view(N, D, B)

    def edges(self):
        """(pre, post, signed_count) as numpy, e.g. to rebuild the network in Brian2."""
        npre = (self.crow[1:] - self.crow[:-1]).cpu()
        pre = torch.repeat_interleave(torch.arange(self.n), npre).numpy()
        return pre, self.col.cpu().numpy(), (self.val / self.p["w_syn"]).cpu().numpy()


def from_connectome(con, keep=None, **kw):
    """Engine over the whole connectome, or over the subgraph induced by `keep` (model indices)."""
    if keep is None:
        return Engine(con.n, con.pre, con.post, con.signed_count, **kw), np.arange(con.n)
    keep = np.unique(keep)
    remap = np.full(con.n, -1, np.int64)
    remap[keep] = np.arange(len(keep))
    m = (remap[con.pre] >= 0) & (remap[con.post] >= 0)
    return Engine(len(keep), remap[con.pre[m]], remap[con.post[m]], con.signed_count[m], **kw), keep
