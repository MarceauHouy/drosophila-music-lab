"""FlyWire v783 connectome, as packaged by Shiu et al. 2024, plus FlyWire annotations.

Weights are synapse counts x (+1 excitatory / -1 inhibitory) [D: NT predictions, Eckstein 2024],
exactly as in the published model. Nothing here is invented: unknown fields stay NaN.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
COMP = RAW / "shiu" / "Completeness_783.csv"
CONN = RAW / "shiu" / "Connectivity_783.parquet"
ANNOT = RAW / "annotations" / "supplemental_files" / "Supplemental_file1_neuron_annotations.tsv"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class Connectome:
    root_ids: np.ndarray          # (N,) int64, model index -> FlyWire root id
    pre: np.ndarray               # (E,) int32 model index
    post: np.ndarray              # (E,) int32
    signed_count: np.ndarray      # (E,) float32, synapse count x sign
    neurons: pd.DataFrame         # annotations indexed by model index (NaN where unannotated)
    files: dict                   # file -> sha256, for run manifests

    @property
    def n(self) -> int:
        return len(self.root_ids)

    def index_of(self, root_ids, strict=False) -> np.ndarray:
        """Model indices of root ids; ids absent from v783 are dropped (or raise if strict)."""
        lut = pd.Series(np.arange(self.n), index=self.root_ids)
        ids = pd.Index(root_ids)
        missing = ids[~ids.isin(lut.index)]
        if len(missing):
            if strict:
                raise KeyError(f"{len(missing)} root ids not in v783 model, e.g. {list(missing[:3])}")
            ids = ids[ids.isin(lut.index)]
        return lut.loc[ids].to_numpy()

    def of_type(self, prefix: str, side: str | None = None) -> np.ndarray:
        t = self.neurons.cell_type.fillna("")
        m = t.str.startswith(prefix)
        if side:
            m &= self.neurons.side == side
        return np.flatnonzero(m.to_numpy())


@lru_cache(maxsize=1)
def load() -> Connectome:
    comp = pd.read_csv(COMP, index_col=0)
    con = pd.read_parquet(CONN, columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    ann = pd.read_csv(ANNOT, sep="\t", low_memory=False).drop_duplicates("root_id").set_index("root_id")
    root_ids = comp.index.to_numpy(dtype=np.int64)
    neurons = ann.reindex(root_ids).reset_index().rename(columns={"index": "root_id"})
    files = {p.name: sha256(p) for p in (COMP, CONN, ANNOT)}
    return Connectome(
        root_ids=root_ids,
        pre=con["Presynaptic_Index"].to_numpy(np.int32),
        post=con["Postsynaptic_Index"].to_numpy(np.int32),
        signed_count=con["Excitatory x Connectivity"].to_numpy(np.float32),
        neurons=neurons,
        files=files,
    )


if __name__ == "__main__":
    c = load()
    print(c.n, "neurons,", len(c.pre), "connections,", int(np.abs(c.signed_count).sum()), "synapses")
    print("annotated:", c.neurons.cell_type.notna().mean().round(3))
