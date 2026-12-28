"""Read the byte-identical release tables and reconcile the numbers used to draw F4."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M = ["scRIVE", "FacilityLocation", "DirectFine", "EntropyQueue", "CoreSetKCenter", "GreedyLargest"]
R = ["LA", "RA", "LV", "RV", "IVS", "APX"]
MP = "DOCK4+M\xd81"
T = ["Adip1", "NC1", "SMC2_art", MP, "Mast", "CD8+T_tem", "NK"]
NAMES = ["Adip1", "NC1", "SMC2 art", "DOCK4+ MP1", "Mast", "CD8+ TEM", "NK"]
SC = ["#A8795C", "#567B8E", "#9B721E", "#715B83", "#AA4499", "#258581", "#465D9D"]
ST = [MP, "Mast", "SMC2_art"]
SN = ["DOCK4+ macrophages 1", "Mast cells", "Arterial smooth muscle 2"]
COL = [SC[3], SC[4], SC[2]]
GC = ["C1QA", "CD68", "KIT", "TPSAB1", "MYH11", "TAGLN"]
GD = ["NPPA", "MYL7", "MYH7", "MYL2"]
DG = ["Atrial_Cardiomyocyte", "Ventricular_Cardiomyocyte"]


def read_tables():
    files = json.loads((HERE / "source_manifest.json").read_text(encoding="utf8"))["data"]
    tables = {}
    for item in files:
        path = HERE / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Input checksum mismatch: {path.name}")
        tables[path.name] = pd.read_csv(path, sep="\t")
    return tables


def upper(tables):
    z = tables["atlas_membership.tsv.gz"]
    a = tables["a_state_fold_coverage.tsv"]
    b = tables["b_regional_counts.tsv"]
    assert z.cell_id.is_unique and len(z) == 9456 and z.S.eq(z.reviewed).all()
    assert np.isfinite(z[["x", "y"]]).all().all()
    assert not a.duplicated(["state", "method", "unit"]).any()
    assert len(a) == 33 * 6 * 4 and a.covered.eq(a.first_rank <= a.budget).all()
    assert a.groupby(["state", "method"]).unit.nunique().eq(4).all()
    counts = a.groupby(["state", "method"]).covered.all().unstack().loc[:, M]
    assert counts.shape == (33, 6) and set(counts.index[counts.any(axis=1)]) == set(T)
    np.testing.assert_array_equal(counts.sum(), [7, 4, 2, 2, 4, 0])
    pools = []
    by = ["author_label", "unit"]
    for k, method in zip("SFDEKG", M):
        selected = z[z[k] & z.qualifies]
        source = a[a.method == method].set_index(["state", "unit"]).sort_index()
        for frame, field in [(z, "evaluated"), (z[z[k]], "encountered"), (selected, "in_qualifying")]:
            observed = frame.groupby(by).size().reindex(source.index, fill_value=0)
            np.testing.assert_array_equal(observed, source[field])
        pools.append(selected[selected.author_label.isin(counts.index[counts[method]])])

    levels = [T, sorted(a.unit.unique()), ["evaluated", "scRIVE qualifying"], R]
    idx = pd.MultiIndex.from_product(levels, names=["state", "unit", "population", "region"])
    b = b.set_index(idx.names).loc[idx]
    assert len(b) == 336
    n = b.cells.to_numpy().reshape(7, 4, 2, 6)
    percentages = b.region_pct.to_numpy().reshape(n.shape)
    for j, frame in enumerate([z, pools[0]]):
        groups = frame.groupby(by + ["region"]).size()
        order = pd.MultiIndex.from_product([T, levels[1], R])
        np.testing.assert_array_equal(n[:, :, j], groups.reindex(order, fill_value=0).to_numpy().reshape(7, 4, 6))
    np.testing.assert_allclose(percentages, 100 * n / n.sum(3, keepdims=True))
    return z, pools, counts, percentages.mean(1)


def marker_planes(tables):
    ct = tables["C_nuclei.tsv.gz"]
    z = tables["atlas_membership.tsv.gz"].set_index("cell_id").loc[ct.cell_id]
    assert len(ct) == 982 and ct.cell_id.is_unique and ct.preparation.eq("Nuclei").all()
    np.testing.assert_array_equal(ct.selected, z.S.to_numpy() & ct.qualifies)
    cts = []
    for i, state in enumerate(ST):
        t = ct[ct.author_label == state].copy()
        t["positive"] = t[GC[2*i:2*i+2]].gt(0).any(axis=1)
        cts.append(t)
    # The renderer checks every window, selected count and positive count against this table.
    return cts, tables["plane_source.tsv"]


def myocardial(tables):
    my = tables["D_nuclei_and_cells.tsv.gz"].copy()
    df = tables["d_myocardial_comparison.tsv"]
    assert len(df) == 126 and not df.duplicated(["unit", "state", "method"]).any()
    assert len(my) == 2671 and my.cell_id.is_unique
    tot = df.groupby("method").covered.sum().loc[M].to_numpy()
    np.testing.assert_array_equal(tot, [2, 2, 4, 0, 2, 5])
    good = df[df.method == "scRIVE"].set_index(["unit", "state"]).covered
    my["uncovered"] = ~good.loc[list(zip(my.unit, my.author_label))].to_numpy()
    missed = my[my.reviewed & my.uncovered]
    assert len(missed) == 128 and missed.preparation.eq("Nuclei").all() and not missed.qualifies.any()
    assert (my.reviewed & my.qualifies).sum() == 56
    paired = missed.groupby(["donor_id", "lineage"]).size().unstack().dropna().loc[:, DG]
    np.testing.assert_array_equal(paired.sum(), [51, 22])
    assert len(paired) == 7
    raw = missed.groupby(["donor_id", "lineage"])[GD + ["library_count"]].sum()
    norm = np.log1p(10000 * raw[GD].div(raw.library_count, axis="index"))
    atr, ven = [norm.xs(label, level="lineage").loc[paired.index] for label in DG]
    dd = (ven - atr).to_numpy()
    pairs = tables["D_pairs.tsv"]
    source = pairs.pivot(index="donor", columns="gene", values="v_minus_a")
    np.testing.assert_allclose(dd, source.loc[paired.index, GD])
    np.testing.assert_array_equal((dd > 0).sum(0), [0, 0, 5, 7])
    return my, dd, tot
