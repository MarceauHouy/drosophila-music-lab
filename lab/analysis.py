"""Measure a recording and translate the measurements into plain French.

Every sentence of the narration is generated from a number shown next to it, so each claim can be
traced to the data. The narration never attributes feelings, preferences or understanding.
Word thresholds (e.g. corr > 0.6 = "suit de près") are presentation choices, not science.
"""
import numpy as np
import pandas as pd
from scipy import signal, sparse, stats

from .refs import KNOWN_ROLES

BIN_MS = 10


def hops_from(con, sources, max_hops=12):
    """Synaptic distance (number of hops) from the stimulated neurons, over all connections."""
    A = sparse.csr_matrix((np.ones(len(con.pre), bool), (con.pre, con.post)), shape=(con.n, con.n))
    d = np.full(con.n, -1, np.int16)
    front = np.zeros(con.n, bool)
    front[sources] = True
    d[sources] = 0
    for h in range(1, max_hops + 1):
        nxt = (A.T @ front) & (d < 0)
        if not nxt.any():
            break
        d[nxt] = h
        front = nxt
    return d


def binned(steps, n_steps, dt_ms, weights=None):
    nb = int(np.ceil(n_steps * dt_ms / BIN_MS))
    return np.bincount((steps * dt_ms // BIN_MS).astype(int), weights=weights, minlength=nb)[:nb]


def measure(rec, b_trials, con, in_idx, ear_info, hop):
    """Metrics for one stimulus whose trials are batch indices `b_trials` of `rec`."""
    dur = rec.n_steps * rec.dt / 1000
    nt = len(b_trials)
    sel = np.isin(rec.trials, b_trials)
    steps, neu = rec.steps[sel], rec.neurons[sel]
    is_in = np.zeros(con.n, bool)
    is_in[in_idx] = True
    down = ~is_in[neu]
    counts = np.bincount(neu[down], minlength=con.n) / nt
    rate = counts / dur
    active = rate >= 1.0
    nrn = con.neurons
    m = dict(duration_s=dur, trials=nt)
    m["input_rate_hz"] = float(np.bincount(neu[~down], minlength=con.n)[in_idx].mean() / nt / dur)
    m["down_spikes_per_s"] = float(counts.sum() / dur)
    m["n_active"] = int(active.sum())
    m["frac_active"] = float(active.mean())
    m["active_by_class"] = nrn.super_class.fillna("non annoté")[active].value_counts().to_dict()
    typ = nrn.cell_type.fillna(nrn.cell_class).fillna(nrn.super_class).fillna("non annoté")
    m["top_types"] = (pd.Series(counts, index=typ)[active].groupby(level=0).sum() / dur).sort_values(ascending=False).head(10).round(1).to_dict()
    m["n_descending"] = int((active & (nrn.super_class == "descending").to_numpy()).sum())
    m["n_motor"] = int((active & (nrn.super_class == "motor").to_numpy()).sum())
    h = hop[active]
    m["max_hops"] = int(h.max()) if len(h) else 0
    m["active_by_hop"] = {int(k): int(v) for k, v in zip(*np.unique(h, return_counts=True))}
    side = nrn.side.to_numpy()
    m["left_right"] = [int((active & (side == "left")).sum()), int((active & (side == "right")).sum())]
    roles = {}
    for t, (desc, src) in KNOWN_ROLES.items():
        ids = np.flatnonzero((nrn.cell_type == t).to_numpy())
        if len(ids) and rate[ids].max() >= 1.0:
            roles[t] = dict(rate_hz=round(float(rate[ids].max()), 1), desc=desc, source=src)
    m["known_roles"] = roles

    # time series (trial-averaged), 10 ms bins
    pin = binned(steps[~down], rec.n_steps, rec.dt) / nt / len(in_idx) / (BIN_MS / 1000)
    pdn = binned(steps[down], rec.n_steps, rec.dt) / nt / (BIN_MS / 1000)
    m["series"] = dict(input_rate=pin, down_rate=pdn)
    if pdn.std() > 0 and pin.std() > 0:
        lags = np.arange(0, 21)
        cc = [np.corrcoef(pin[: len(pin) - L], pdn[L:])[0, 1] for L in lags]
        m["lag_ms"], m["corr_input"] = int(lags[int(np.nanargmax(cc))] * BIN_MS), float(np.nanmax(cc))
        nper = 400  # 4 s segments: 0.25 Hz resolution; coherence needs >= 4 segments to mean anything
        f, pxx = signal.welch(pin - pin.mean(), fs=1000 / BIN_MS, nperseg=min(len(pin), nper))
        band = (f >= 0.5) & (f <= 8)
        if band.any() and pxx[band].max() > 3 * np.median(pxx[band]):
            m["beat_hz"] = float(f[band][np.argmax(pxx[band])])
        if "beat_hz" in m and len(pin) >= 2.5 * nper:  # Welch 50 % overlap -> >= 4 segments
            f_beat = m["beat_hz"]
            fc, coh = signal.coherence(pin, pdn, fs=1000 / BIN_MS, nperseg=nper)
            m["beat_coherence"] = float(np.interp(f_beat, fc, coh))
        bands = {}
        cfs = ear_info["cfs"]
        env = (ear_info["chan_rates"]["left"] + ear_info["chan_rates"]["right"]) / 2
        env10 = env[:, : env.shape[1] // BIN_MS * BIN_MS].reshape(env.shape[0], -1, BIN_MS).mean(-1)
        L = min(env10.shape[1], len(pdn))
        for name, lo, hi in (("graves", 0, 300), ("médiums", 300, 2000), ("aigus", 2000, 1e9)):
            e = env10[(cfs >= lo) & (cfs < hi)].mean(0)[:L]
            bands[name] = float(np.corrcoef(e, pdn[:L])[0, 1]) if e.std() > 0 else float("nan")
        m["band_corr"] = bands
    env = (ear_info["chan_rates"]["left"] + ear_info["chan_rates"]["right"]) / 2
    m["dominant_cf_hz"] = float(ear_info["cfs"][np.argmax(env.mean(1))]) if env.max() > 0 else None
    m["active_neurons"] = np.flatnonzero(np.bincount(neu, minlength=con.n) > 0)  # incl. ear neurons, for the viewer
    m["rates"] = rate
    return m


def _w(c):
    return "suit de près" if c > 0.6 else "suit en partie" if c > 0.3 else "ne suit guère"


def narrate(name, m, n_total):
    """French text built only from the measurements in m."""
    if m["input_rate_hz"] < 0.5:
        return (f"## {name}\n\nL'oreille n'a rien transmis, donc aucun neurone ne s'est activé. Ce modèle n'a "
                "pas d'activité spontanée (pas de bruit de fond) : le silence donne un cerveau entièrement silencieux. "
                "C'est une propriété du modèle publié, pas une observation sur la mouche.\n")
    L = [f"## {name}\n"]
    L.append(f"**Ce que le cerveau a reçu.** L'oreille artificielle a fait décharger les neurones de l'organe de "
             f"Johnston à {m['input_rate_hz']:.0f} Hz en moyenne"
             + (f" ; l'énergie était surtout autour de {m['dominant_cf_hz']:.0f} Hz" if m["dominant_cf_hz"] else "")
             + (f" ; une pulsation régulière a été détectée à {m['beat_hz']:.2f} Hz (≈ {m['beat_hz'] * 60:.0f} BPM)" if "beat_hz" in m else "")
             + ".\n")
    cls = ", ".join(f"{v} {k}" for k, v in list(m["active_by_class"].items())[:4])
    L.append(f"**Comment il a réagi.** {m['n_active']} neurones sur {n_total} ({100 * m['frac_active']:.2f} %) ont "
             f"déchargé à plus de 1 Hz (classes : {cls}). L'activité s'est propagée jusqu'à {m['max_hops']} synapses "
             f"de l'oreille. Côté gauche / droit du cerveau : {m['left_right'][0]} / {m['left_right'][1]} neurones actifs.\n")
    if "corr_input" in m:
        s = (f"**Ce qu'il suit.** L'activité du cerveau {_w(m['corr_input'])} ce qui arrive de l'oreille "
             f"(corrélation {m['corr_input']:.2f}, avec {m['lag_ms']} ms de retard).")
        if "beat_coherence" in m:
            s += (f" À la pulsation de {m['beat_hz'] * 60:.0f} BPM, la cohérence entre son et activité est de "
                  f"{m['beat_coherence']:.2f} (0 = indépendant, 1 = synchronisé).")
        bc = {k: v for k, v in m.get("band_corr", {}).items() if v == v}
        if bc:
            best = max(bc, key=bc.get)
            s += (" Corrélation avec chaque bande : " + ", ".join(f"{k} {v:.2f}" for k, v in bc.items())
                  + f" ; c'est l'enveloppe des {best} qui ressemble le plus à l'activité.")
        L.append(s + "\n")
    tops = ", ".join(f"{k} ({v:.0f} spikes/s)" for k, v in list(m["top_types"].items())[:6])
    L.append(f"**Où.** Les types de neurones les plus actifs (hors oreille) : {tops}.\n")
    s = (f"**Jusqu'où.** {m['n_descending']} neurones descendants (qui envoient des signaux vers le corps) et "
         f"{m['n_motor']} motoneurones ont été activés.")
    for t, r in m["known_roles"].items():
        s += (f" {t} a déchargé à {r['rate_hz']} Hz ; dans la littérature ce neurone est décrit comme {r['desc']} "
              f"({r['source']}) : c'est une prédiction du modèle, pas un comportement observé.")
    L.append(s + "\n")
    L.append("*Ce que ces chiffres ne disent pas : rien sur un plaisir, une émotion ou une compréhension. Ils décrivent "
             "comment un modèle à seuil du connectome réel transforme le signal d'une oreille inventée.*\n")
    return "\n".join(L)


RANK_METRICS = {
    "down_spikes_per_s": "activité déclenchée (spikes/s hors oreille)",
    "n_active": "étendue (neurones actifs)",
    "max_hops": "profondeur de propagation (synapses)",
    "corr_input": "fidélité au signal d'entrée (corrélation)",
    "beat_coherence": "synchronisation sur la pulsation (cohérence)",
    "n_descending": "neurones descendants activés",
}


def rank(results):
    """results: {name: metrics}. Per-metric ranking, shown next to the input-drive ranking."""
    names = list(results)
    drive = np.array([results[n]["input_rate_hz"] for n in names])
    out = ["# Classement de la collection\n",
           "Il n'y a pas de « meilleure » piste : chaque classement trie selon UNE mesure. La colonne ρ compare chaque "
           "classement au simple classement par intensité d'entrée (taux moyen de l'oreille). Un ρ proche de 1 "
           "veut dire que le cerveau ne fait que refléter l'intensité que l'oreille lui envoie.\n",
           "Avec un seul extrait et un seul essai par piste, il n'y a pas encore d'intervalle de confiance : "
           "lancez `--trials 5` pour mesurer la reproductibilité.\n"]
    out.append("Intensité d'entrée : " + " > ".join(f"{n} ({d:.0f} Hz)" for n, d in sorted(zip(names, drive), key=lambda x: -x[1])) + "\n")
    for key, label in RANK_METRICS.items():
        vals = np.array([results[n].get(key, np.nan) for n in names], float)
        ok = ~np.isnan(vals)
        if ok.sum() < 2:
            continue
        rho = stats.spearmanr(vals[ok], drive[ok]).statistic if ok.sum() > 2 else float("nan")
        order = sorted([(n, v) for n, v, o in zip(names, vals, ok) if o], key=lambda x: -x[1])
        rho_s = "n/a" if rho != rho else f"{rho:.2f}"
        out.append(f"## {label}  (ρ avec l'intensité d'entrée = {rho_s})\n")
        out += [f"{i + 1}. {n} : {v:.3g}" for i, (n, v) in enumerate(order)]
        out.append("")
    return "\n".join(out)
