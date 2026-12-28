"""Step 3. Read the results of the run packages and summarize the response of every stored suite.

    python 3_summarize.py [--runs runs] [--out out]

Writes, into --out:
    response_table.csv     every candidate record and component: peak story drift ratio, roof acceleration, ...
    story_drifts_Tstar<T>s.csv  the same records, peak drift ratio of every story
    suite_stats.csv        every stored suite: median and dispersion of each response
    summary_by_method.csv  each method across seeds: medians, ratios to CS_Selection, seed-to-seed spread
    summary.md             the same numbers in sentences, for drafting the text
    table_structure.tex    a LaTeX table (R = 4)
    fig_structure.pdf/png  a figure (R = 4) in the style of the paper; fig_structure_a, _b, _c and _legend are
                           its panels and legend as separate files (the paper labels them in LaTeX)

Response of a record: the geometric mean of its two horizontal components, each analyzed separately.
Median of a suite: the exponential of the mean of the log responses; dispersion: their standard deviation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import kitlib as kl

RESPONSES = {"drift": "Peak story drift ratio, largest over the stories", "roof_acc": "Peak roof acceleration (g)"}
MAIN_R = 4.0


def load_runs(runs: Path):
    """(case, R) -> {rsn: {component: record of responses}}, and (case, R) -> facts about the model."""
    table, facts = {}, {}
    for d in sorted(runs.iterdir()):
        if not ((d / "manifest.json").exists() and (d / "results.json").exists()):
            continue
        man, res = json.loads((d / "manifest.json").read_text()), json.loads((d / "results.json").read_text())
        par = man["model"]["parameters"]
        ex = par["example"]
        key = (str(ex["case"]), float(ex["strength_reduction"]))
        source = {m["id"]: m["source"] for m in man["motions"]}
        weight = par["g"] * sum(par["masses"])
        rows = table.setdefault(key, {})
        for r in res["motions"]:
            s = source[r["motion"]]
            rows.setdefault(int(s["rsn"]), {})[int(s["component"])] = {
                "status": r["status"], "drift": max(r["peak_story_drift_ratio"]), "roof_acc": r["peak_floor_acceleration_g"][-1],
                "base_shear_coefficient": r["peak_base_shear"] / weight, "residual_drift": max(r["residual_story_drift_ratio"]),
                "story_drifts": r["peak_story_drift_ratio"], "scale_factor": r["scale_factor"]}
        facts[key] = {"package": d.name, "stories": par["stories"], "periods_s": res["model"].get("periods_s"),
                      "yield_coefficient": ex["yield_coefficient"], "completed": res["completed"], "failed": res["failed"],
                      "openseespy": res.get("environment", {}).get("openseespy")}
    return table, facts


def record_level(rows: dict, name: str):
    """rsn -> log response of the record (geometric mean of the two components), for records whose two runs completed."""
    out = {}
    for rsn, comps in rows.items():
        if len(comps) == 2 and all(c["status"] == "completed" and c[name] > 0 for c in comps.values()):
            out[rsn] = float(np.mean([np.log(c[name]) for c in comps.values()]))
    return out


def reference(p: dict, logs: dict, rng, draws: int = 200_000):
    """What the target distribution implies for a response, as in the paper's oscillator check: a least-squares fit of
    the log response to the scaled log spectrum at a few periods over the candidates, evaluated on spectra drawn from
    the target, residual added. The fit's residual says whether this is usable as a reference."""
    periods = np.array(p["periods"]); k = p["index_t_star"]; t = periods[k]
    cols = []
    for w in (0.2 * t, t / 3.0, 0.5 * t, 1.5 * t, 2.0 * t, 3.0 * t):
        if periods.min() * 0.9 <= w <= periods.max() * 1.1:
            i = int(np.argmin(np.abs(np.log(periods / w))))
            if i != k and i not in cols:
                cols.append(i)
    rsn = np.array(p["pool_rsn"]); keep = np.array([r in logs for r in rsn])
    if keep.sum() < 5 * (len(cols) + 1):
        return None
    x = (np.array(p["pool_ln_sa_unscaled"]) + np.log(np.array(p["pool_scale"]))[:, None])[keep][:, cols]
    y = np.array([logs[r] for r in rsn[keep]])
    a = np.column_stack([np.ones(len(y)), x])
    coef, *_ = np.linalg.lstsq(a, y, rcond=None)
    res = y - a @ coef
    s_res = float(np.std(res, ddof=a.shape[1]))
    mean = np.array(p["mean_ln_sa"])[cols]; cov = np.array(p["cov_ln_sa"])[np.ix_(cols, cols)]
    w, v = np.linalg.eigh(0.5 * (cov + cov.T))
    z = mean + (rng.standard_normal((draws, len(cols))) * np.sqrt(np.clip(w, 0.0, None))) @ v.T
    ln = np.column_stack([np.ones(draws), z]) @ coef + rng.standard_normal(draws) * s_res
    return {"median": float(np.exp(np.median(ln))), "dispersion": float(np.std(ln)), "residual": s_res,
            "r2": float(1.0 - res.var() / y.var()), "records": int(len(y)), "periods_s": [float(periods[i]) for i in cols]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=kl.HERE / "runs", type=Path)
    ap.add_argument("--out", default=kl.HERE / "out", type=Path)
    a = ap.parse_args()
    table, facts = load_runs(a.runs)
    if not table:
        print(f"No results were found under {a.runs}. Run steps 1 and 2 first.")
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    problem, suites = kl.load_problem(), kl.load_suites()
    rng = np.random.default_rng(20261206)

    with open(a.out / "response_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_star_s", "R", "RSN", "component", "status", "scale_factor", "peak_story_drift_ratio", "roof_acceleration_g",
                    "base_shear_coefficient", "residual_story_drift_ratio"])
        for (case, r), rows in sorted(table.items(), key=lambda kv: (float(kv[0][0]), kv[0][1])):
            for rsn in sorted(rows):
                for comp, c in sorted(rows[rsn].items()):
                    w.writerow([case, f"{r:g}", rsn, comp, c["status"], f"{c['scale_factor']:.6f}", f"{c['drift']:.6g}", f"{c['roof_acc']:.6g}",
                                f"{c['base_shear_coefficient']:.6g}", f"{c['residual_drift']:.6g}"])

    for case in sorted({c for c, _ in table}, key=float):
        stories = max(len(c["story_drifts"]) for (cc, _), rows in table.items() if cc == case for comps in rows.values() for c in comps.values())
        with open(a.out / f"story_drifts_Tstar{case}s.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_star_s", "R", "RSN", "component", "status"] + [f"peak_drift_ratio_story_{i}" for i in range(1, stories + 1)])
            for (cc, r), rows in sorted(table.items(), key=lambda kv: (float(kv[0][0]), kv[0][1])):
                if cc == case:
                    for rsn in sorted(rows):
                        for comp, c in sorted(rows[rsn].items()):
                            w.writerow([case, f"{r:g}", rsn, comp, c["status"]] + [f"{v:.6g}" for v in c["story_drifts"]])

    stats, refs, logs_all = [], {}, {}
    for (case, r), rows in table.items():
        for name in RESPONSES:
            logs = record_level(rows, name)
            logs_all[(case, r, name)] = logs
            refs[(case, r, name)] = reference(problem[case], logs, rng)
            for s in suites:
                if f"{s['t_star']:g}" != case:
                    continue
                v = np.array([logs[x] for x in s["rsn"] if x in logs])
                if len(v) < 3:
                    continue
                stats.append({"case": case, "R": r, "response": name, "n": s["n"], "method": s["method"], "seed": s["seed"],
                              "median": float(np.exp(v.mean())), "dispersion": float(v.std(ddof=1)), "used": int(len(v)), "coverage": len(v) / s["n"]})
    with open(a.out / "suite_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)

    # by method, across seeds; ratios are paired with the CS_Selection suite of the same case, size and seed
    cell = defaultdict(dict)
    for s in stats:
        cell[(s["case"], s["R"], s["response"], s["n"], s["seed"])][s["method"]] = s
    by = defaultdict(lambda: defaultdict(list))
    for (case, r, name, n, seed), m in cell.items():
        for method, s in m.items():
            g = by[(case, r, name, method)]
            g["median"].append(s["median"]); g["dispersion"].append(s["dispersion"]); g["n"].append(n); g["coverage"].append(s["coverage"])
            if "cs_selection" in m:
                g["ratio"].append(s["median"] / m["cs_selection"]["median"])
                g["dispersion_difference"].append(s["dispersion"] - m["cs_selection"]["dispersion"])
    summary = []
    for (case, r, name, method), g in sorted(by.items(), key=lambda kv: (float(kv[0][0]), kv[0][1], kv[0][2], list(kl.METHODS).index(kv[0][3]))):
        n_arr, med = np.array(g["n"]), np.array(g["median"])
        seed_sd = [float(np.std(np.log(med[n_arr == n]), ddof=1)) for n in sorted(set(g["n"])) if (n_arr == n).sum() > 1]
        ref = refs[(case, r, name)]
        row = {"case": case, "R": r, "response": name, "method": method, "suites": len(med),
               "median_of_suite_medians": float(np.median(med)), "median_dispersion": float(np.median(g["dispersion"])),
               "ratio_to_cs_selection_min": float(np.min(g["ratio"])) if g["ratio"] else np.nan,
               "ratio_to_cs_selection_median": float(np.median(g["ratio"])) if g["ratio"] else np.nan,
               "ratio_to_cs_selection_max": float(np.max(g["ratio"])) if g["ratio"] else np.nan,
               "seed_to_seed_sd_min": min(seed_sd) if seed_sd else np.nan, "seed_to_seed_sd_max": max(seed_sd) if seed_sd else np.nan,
               "lowest_coverage": float(np.min(g["coverage"])),
               "reference_median": ref["median"] if ref else np.nan, "reference_dispersion": ref["dispersion"] if ref else np.nan,
               "reference_fit_residual": ref["residual"] if ref else np.nan}
        summary.append(row)
    with open(a.out / "summary_by_method.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    lines = ["# Structural example: numbers for the text", "",
             "Response of a record: geometric mean of its two horizontal components. Suites are those stored with the paper's benchmarks.", ""]
    for key in sorted(facts, key=lambda k: (float(k[0]), k[1])):
        fct = facts[key]
        periods = ", ".join(f"{t:.3g}" for t in (fct["periods_s"] or [])[:3])
        lines.append(f"- T* = {key[0]} s, R = {key[1]:g}: {fct['stories']} stories, periods {periods} s, yield coefficient {fct['yield_coefficient']:.3f}; "
                     f"{fct['completed']} runs completed, {fct['failed']} failed (OpenSeesPy {fct['openseespy']}).")
    lines.append("")
    for row in summary:
        label = kl.METHODS[row["method"]]
        unit = "%" if row["response"] == "drift" else " g"
        scale = 100.0 if row["response"] == "drift" else 1.0
        text = (f"- T* = {row['case']} s, R = {row['R']:g}, {RESPONSES[row['response']].split(',')[0].lower()}, {label}: median of suite medians "
                f"{scale * row['median_of_suite_medians']:.3g}{unit}, median dispersion {row['median_dispersion']:.2f}, "
                f"seed-to-seed standard deviation of the log median {row['seed_to_seed_sd_min']:.3f} to {row['seed_to_seed_sd_max']:.3f}")
        if row["method"] != "cs_selection":
            text += (f"; suite median {row['ratio_to_cs_selection_min']:.2f} to {row['ratio_to_cs_selection_max']:.2f} times that of the "
                     f"CS_Selection suite of the same size and seed (median {row['ratio_to_cs_selection_median']:.2f})")
        lines.append(text + f" ({row['suites']} suites; lowest share of a suite analyzed {100 * row['lowest_coverage']:.0f}%).")
    lines += ["", "## Reference implied by the target (fit over the candidates; use only if the residual is small)", ""]
    for (case, r, name), ref in sorted(refs.items(), key=lambda kv: (float(kv[0][0]), kv[0][1], kv[0][2])):
        if ref:
            lines.append(f"- T* = {case} s, R = {r:g}, {name}: median {ref['median']:.4g}, dispersion {ref['dispersion']:.2f}; fit residual "
                         f"{ref['residual']:.2f}, R2 {ref['r2']:.2f}, {ref['records']} records, spectrum at {', '.join(f'{t:g}' for t in ref['periods_s'])} s.")
    (a.out / "summary.md").write_text("\n".join(lines) + "\n")

    main_cases = sorted({c for (c, r) in table if r == MAIN_R}, key=float)
    if main_cases:
        make_table(a.out, summary, main_cases)
        make_figure(a.out, stats, table, suites, main_cases[0] if "1" not in main_cases else "1")
    print(f"Wrote {a.out}: response_table.csv, suite_stats.csv, summary_by_method.csv, summary.md" + (", table_structure.tex, fig_structure" if main_cases else ""))
    return 0


def make_table(out: Path, summary: list[dict], cases: list[str]):
    rows = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
            r" & & \multicolumn{3}{c}{Peak story drift ratio} & \multicolumn{3}{c}{Peak roof acceleration} \\",
            r"\cmidrule(lr){3-5}\cmidrule(l){6-8}",
            r"$T^*$ (s) & Selection & median (\%) & dispersion & ratio & median (g) & dispersion & ratio \\", r"\midrule"]
    for case in cases:
        for method in kl.METHODS:
            d = next((r for r in summary if r["case"] == case and r["R"] == MAIN_R and r["method"] == method and r["response"] == "drift"), None)
            p = next((r for r in summary if r["case"] == case and r["R"] == MAIN_R and r["method"] == method and r["response"] == "roof_acc"), None)
            if not d or not p:
                continue
            ratio = lambda r: "--" if method == "cs_selection" else f"{r['ratio_to_cs_selection_min']:.2f}--{r['ratio_to_cs_selection_max']:.2f}"
            rows.append(f"{case} & {kl.METHODS[method].replace('_', chr(92) + '_')} & {100 * d['median_of_suite_medians']:.2f} & {d['median_dispersion']:.2f} & {ratio(d)} & "
                        f"{p['median_of_suite_medians']:.2f} & {p['median_dispersion']:.2f} & {ratio(p)} \\\\")
    rows += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_structure.tex").write_text("% Written by 3_summarize.py; do not edit.\n" + "\n".join(rows) + "\n")


def make_figure(out: Path, stats: list[dict], table: dict, suites: list[dict], case: str):
    import matplotlib
    matplotlib.use("Agg")
    import paper_style as ps

    ps.apply()
    shown = ["cs_selection", "anneal", "anneal_corr1"]
    color = {"cs_selection": ps.OKABE_ITO["vermillion"], "anneal": ps.OKABE_ITO["purple"], "anneal_corr1": ps.OKABE_ITO["sky"]}
    marker = {"cs_selection": "*", "anneal": "P", "anneal_corr1": "v"}
    style = {"cs_selection": "--", "anneal": "-.", "anneal_corr1": "-"}
    fig, axes = ps.figure("full", aspect=0.40, ncols=3)
    sizes = sorted({s["n"] for s in stats if s["case"] == case and s["R"] == MAIN_R})
    for ax, field, ylabel in ((axes[0], "median", "Median peak story\ndrift ratio (%)"), (axes[1], "dispersion", "Dispersion of\ndrift ratio")):
        for m in shown:
            q = []
            for n in sizes:
                v = np.array([s[field] for s in stats if s["case"] == case and s["R"] == MAIN_R and s["response"] == "drift" and s["method"] == m and s["n"] == n])
                q.append(np.percentile(v, [25, 50, 75]) * (100.0 if field == "median" else 1.0) if len(v) else [np.nan] * 3)
            q = np.array(q)
            ax.fill_between(sizes, q[:, 0], q[:, 2], color=color[m], alpha=0.18, linewidth=0)
            ax.plot(sizes, q[:, 1], color=color[m], marker=marker[m], linestyle=style[m], label=kl.METHODS[m])
        ax.set_xlabel("Suite size $n$ (records)"); ax.set_ylabel(ylabel); ax.set_xticks(sizes)
    rows = table[(case, MAIN_R)]
    n_profile = 30 if 30 in sizes else sizes[-1]
    ax = axes[2]
    for m in shown:
        profiles = []
        for s in suites:
            if f"{s['t_star']:g}" == case and s["n"] == n_profile and s["method"] == m:
                rec = [np.mean([np.log(c["story_drifts"]) for c in rows[x].values()], axis=0) for x in s["rsn"]
                       if x in rows and len(rows[x]) == 2 and all(c["status"] == "completed" for c in rows[x].values())]
                if len(rec) >= 3:
                    profiles.append(100.0 * np.exp(np.mean(rec, axis=0)))
        if profiles:
            med = np.median(np.array(profiles), axis=0)
            ax.plot(med, np.arange(1, len(med) + 1), color=color[m], marker=marker[m], linestyle=style[m])
    ax.set_xlabel("Peak story\ndrift ratio (%)"); ax.set_ylabel("Story")
    ax.text(0.97, 0.95, f"$n={n_profile}$", transform=ax.transAxes, ha="right", va="top", fontsize=ps.PAPER["small_pt"])
    ax.set_yticks(range(1, len(next(iter(rows.values()))[1]["story_drifts"]) + 1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    ps.save_panels(fig, axes, out / "fig_structure")


if __name__ == "__main__":
    sys.exit(main())
