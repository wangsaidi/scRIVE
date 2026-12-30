"""Offline audit of Supplemental Table S5b from the archived simulation runs."""
import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np


RECORDS = Path(__file__).with_name("S5b_records.zip")
SHA256 = "3562f190ece51cde73859d65c4e9cd4d538eadeb9bb2c58b3661b22174235983"
GATES = (
    "clean_stratum_rare_superiority",
    "minimum_scenario_rare_difference",
    "minimum_scenario_common_difference",
    "pooled_donor_supported_noninferiority_vs_GlobalOnly",
    "null_interval_includes_zero",
    "null_absolute_mean_below_0p02",
    "all_sequence_certificates",
    "all_runs_retained",
)
METRICS = ("rare", "common", "donor_supported_rare")
CERTIFICATES = ("certificate_all_groups_once", "certificate_monotone", "certificate_diminishing")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def equal(actual, expected, label):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10, equal_nan=False, err_msg=label)


def rows(z, stem):
    raw = gzip.decompress(z.read(stem + ".tsv.gz")).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(raw), delimiter="\t"))


def seed(*parts):
    # Same seed convention as the registered analysis. Pair order is significant.
    text = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[4:8], "big")


def auc(row, metric, budgets):
    y = [0.0] + [float(row[metric + "_recall_" + str(b).replace(".", "p")]) for b in budgets]
    require(all(0 <= a <= b <= 1 for a, b in zip(y, y[1:])), "invalid recall curve")
    x = [0.0, *budgets]
    area = sum((x[j] - x[j-1]) * (y[j] + y[j-1]) / 2 for j in range(1, len(x)))
    result = area / x[-1]
    require(abs(result - float(row[metric + "_auc"])) < 1e-12, f"{metric} AUC mismatch")
    return result


def collect(records, reg, scenarios, family, repeats, offset):
    methods = set(reg[family + "_methods"])
    groups = {}
    n_cert = 0
    for r in records:
        setting = float(r["posterior_signal"]), int(r["donor_recurrence"]), float(r["posterior_decoy_fraction"])
        rep, method = int(r["replicate"]), r["method_id"]
        key = (*setting, rep)
        group = groups.setdefault(key, {})
        require(method in methods and method not in group, f"duplicate or unknown run {key} {method}")
        require(int(r["seed"]) == seed(reg["base_seed"], "instance", *setting, offset + rep), "instance seed")
        if family == "null":
            require(int(r["null_shuffle_seed"]) == seed(reg["base_seed"], "null", rep), "shuffle seed")
        flags = [r[c] for c in CERTIFICATES]
        require(all(flag in ("True", "False") for flag in flags), "missing certificate field")
        n_cert += all(flag == "True" for flag in flags)
        metrics = METRICS if setting[1] >= 2 else METRICS[:2]
        group[method] = {name: auc(r, name, reg["action_budgets"]) for name in metrics}
        if setting[1] == 1:
            require(math.isnan(float(r["donor_supported_rare_auc"])), "one-donor endpoint must be undefined")
    expected = {(*setting, k) for setting in scenarios for k in range(repeats)}
    require(set(groups) == expected, f"{family}: wrong set of replicates")
    require(all(set(group) == methods for group in groups.values()), f"{family}: incomplete pairing")
    return groups, n_cert, len(expected) * len(methods)


def interval(values, reg, tag):
    x = np.array(values, dtype=float)
    rng = np.random.Generator(np.random.PCG64(seed(reg["bootstrap_seed"], "gate", tag)))
    draws = rng.integers(len(x), size=(reg["bootstrap_replicates"], len(x)))
    bounds = np.quantile(x[draws].mean(axis=1), (0.025, 0.975))
    return (float(x.mean()), *map(float, bounds))


def difference(group, metric="rare", comparator="FacilityOnly"):
    return group["scRIVE"][metric] - group[comparator][metric]


def recompute(z, reg):
    grid = list(itertools.product(reg["rare_posterior_signals"], reg["rare_donor_recurrences"],
                                  reg["posterior_decoy_fractions"]))
    base = [(0.30, 2, 0.05)]
    families = [
        ("main_grid", "main", grid, reg["main_replicates_per_scenario"], 0),
        ("ablation", "ablation", base, reg["ablation_replicates"], 10000),
        ("null", "null", base, reg["null_replicates"], 20000),
    ]
    groups, counts = {}, []
    certified = expected = 0
    for stem, name, settings, repeats, offset in families:
        records = rows(z, stem + "_replicates")
        groups[name], passed, required = collect(records, reg, settings, name, repeats, offset)
        counts.append(len(records))
        certified += passed
        expected += required
    total = sum(counts)
    print("Method runs (grid, ablation, permutation):", *counts)
    print("All three archived queue flags true:", certified, "of", total)
    main = groups["main"]
    clean = [difference(g) for k, g in main.items() if k[2] == 0]
    donor = [difference(g, "donor_supported_rare", "GlobalOnly") for k, g in main.items() if k[1] >= 2]
    null = [difference(g) for g in groups["null"].values()]
    require((len(clean), len(donor), len(null)) == (360, 720, 200), "invalid bootstrap dimensions")
    # Resample pairs, not the separate method scores. The post hoc grid CI is not used.
    intervals = {tag: interval(v, reg, tag) for tag, v in (("clean", clean), ("donor", donor), ("null", null))}
    for tag, (mean, low, high) in intervals.items():
        print(f"{tag}: {100*mean:+.4f} [{100*low:+.4f}, {100*high:+.4f}] AUC points")
    results = {}
    for setting in grid:
        pairs = [g for k, g in main.items() if k[:3] == setting]
        rare = np.array([difference(g) for g in pairs])
        means = [np.mean([g[m]["rare"] for g in pairs]) for m in ("scRIVE", "FacilityOnly")]
        results[setting] = [len(pairs), *means, rare.mean(), (rare > 1e-10).sum(),
                            (abs(rare) <= 1e-10).sum(), (rare < -1e-10).sum(),
                            np.mean([difference(g, "common") for g in pairs])]
    worst = []
    for name, i in (("rare", 3), ("common", 7)):
        k = min(grid, key=lambda x: results[x][i])
        worst.append(results[k][i])
        print(f"Minimum {name}: {100*worst[-1]:+.7f} points at {k} (signal, donors, decoy fraction)")
    obs = [intervals["clean"][1], *worst, intervals["donor"][1],
           intervals["null"][1:], abs(intervals["null"][0]), certified, total]
    policy = reg["decision_gate"]
    for flag in ("null_interval_must_include_zero", "all_sequence_certificates_required", "all_runs_must_be_retained"):
        require(policy[flag] is True, f"inactive criterion: {flag}")
    thresholds = [policy["clean_stratum_rare_difference_lower_95_must_exceed"],
                  policy["minimum_scenario_mean_rare_difference"],
                  policy["minimum_scenario_mean_common_difference"],
                  policy["pooled_donor_supported_scrive_minus_global_lower_95_minimum"],
                  0, policy["null_absolute_mean_difference_must_be_below"], expected, expected]
    passed = [obs[0] > thresholds[0], obs[1] >= thresholds[1], obs[2] >= thresholds[2],
              obs[3] >= thresholds[3], obs[4][0] <= 0 <= obs[4][1], obs[5] < thresholds[5],
              certified == total, total == expected]
    return results, counts, intervals, obs, thresholds, passed


def check_archive(z, counts, intervals, obs, passed):
    receipt = json.loads(z.read("receipt.json"))
    for name, sha in receipt["artifact_hashes"].items():
        require(hashlib.sha256(z.read(name)).hexdigest() == sha, name)
    for tag, field in (("clean", "clean_stratum_rare_difference"),
                       ("donor", "pooled_donor_supported_scRIVE_minus_GlobalOnly"),
                       ("null", "null_rare_difference")):
        equal(intervals[tag], [receipt[field][k] for k in ("mean", "bootstrap_95_low", "bootstrap_95_high")], tag)
    require(counts == [receipt[k + "_method_runs"] for k in ("main", "ablation", "null")], "run counts")
    saved = rows(z, "decision_gate")
    require(tuple(r["gate_id"] for r in saved) == GATES, "gate IDs")
    for i, r in enumerate(saved):
        recorded = json.loads(r["observed"].lower())
        if i < 6:
            equal(obs[i], recorded, GATES[i])
        else:
            require(recorded == passed[i], GATES[i])
        require(str(passed[i]) == r["pass"], f"decision mismatch: {GATES[i]}")
        print(f"{i+1}. {GATES[i]}: {'Pass' if passed[i] else 'Fail'}")
    require((not all(passed)) == (receipt["decision"] == "STOP_P46_MECHANISM_STRESS_GATE_NOT_MET"),
            "overall decision mismatch")


def check_workbook(filename, results, counts, obs, thresholds, passed):
    from openpyxl import load_workbook

    wb = load_workbook(filename, read_only=True, data_only=True)
    try:
        sheet = {i: row for i, row in enumerate(wb["S5"].values, 1)}
    finally:
        wb.close()
    seen = set()
    for i in range(50, 77):
        k = sheet[i][:3]
        require(k in results and k not in seen, f"condition at row {i}")
        seen.add(k)
        n, a, b, diff, wins, ties, losses, _ = results[k]
        equal(sheet[i][3:10], [n, a*100, b*100, diff*100, wins, ties, losses], f"S5 row {i}")
    require(seen == set(results), "incomplete grid")
    for j, op in enumerate((">", "\u2265", "\u2265", "\u2265", "includes", "<", "equals", "equals")):
        i = 291 + j
        scale = 100 if j < 6 else 1
        actual = sheet[i]
        require(actual[3] == op, f"S5 rule D{i}")
        equal(actual[4], scale * thresholds[j], f"S5 threshold E{i}")
        equal(actual[5], scale * (obs[j][0] if j == 4 else obs[j]), f"S5 observation F{i}")
        if j == 4:
            equal(actual[6], scale * obs[j][1], "S5 null upper limit G295")
        require(actual[7] == ("Pass" if passed[j] else "Fail"), f"S5 decision H{i}")
    equal(sheet[300][2:5], counts, "S5 counts C300:E300")
    require(sheet[300][7] == sum(passed), "S5 total H300")
    require(sheet[300][8] == ("All criteria met" if all(passed) else "Stress test failed"), "S5 I300")
    print("Workbook matched: 27 settings, 8 criteria, run counts and overall decision.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path, help="Also check the article workbook with the S5b continuation.")
    args = parser.parse_args()
    data = RECORDS.read_bytes()
    require(hashlib.sha256(data).hexdigest() == SHA256, "S5b_records.zip checksum mismatch")
    with ZipFile(io.BytesIO(data)) as z:
        reg = json.loads(z.read("mechanism_stress_registry_v1.json"))
        results, counts, intervals, obs, thresholds, passed = recompute(z, reg)
        check_archive(z, counts, intervals, obs, passed)
    if args.workbook:
        check_workbook(args.workbook, results, counts, obs, thresholds, passed)
    print(f"S5b verified: {sum(passed)}/8 passed. Stress test {'passed' if all(passed) else 'failed'}.")


if __name__ == "__main__":
    main()
