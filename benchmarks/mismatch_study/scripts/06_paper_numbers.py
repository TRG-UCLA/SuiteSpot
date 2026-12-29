"""Table 4 of the paper (tab:closeenough) and the numbers in the last paragraph of Section 5.6.

Usage: python 06_paper_numbers.py OUT [OTHER]
  OUT    folder with split.csv (the stored results are in out/run1)
  OTHER  optional second folder with split.csv, for example a rerun; its rows are compared with OUT

Needs numpy and pandas only: no SuiteSpot and no suites files.  The table and the wording of the paper
as of 26 December 2026 are kept below, so the script says whether a folder still gives them.  If the
paper changes, change PAPER_TABLE and the quoted wording here with it.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SIZES = (10, 20, 30, 40)
LEVELS = ["random", "matched", "matched_opt", "greedy1", "greedy", "coordinate", "anneal"]
SEARCHED = ["greedy1", "greedy", "coordinate", "anneal"]
ROW_NAME = {"random": "Random",
            "matched": "Simulated spectra matched in turn, no search",
            "matched_opt": "Simulated spectra assigned, no search",
            "greedy1": "Greedy, one sweep",
            "greedy": "Greedy, two sweeps",
            "coordinate": "CD",
            "anneal": "Annealed Gibbs sampling (default)"}
# Table 4 as printed (R = 4): mismatch for 10, 20, 30, 40 records, then error in % for the same sizes
PAPER_TABLE = {"random": "6.3 5.1 4.9 4.8 13.1 8.8 7.3 6.7",
               "matched": "0.97 0.66 0.56 0.52 7.0 5.3 4.2 3.6",
               "matched_opt": "0.76 0.57 0.50 0.48 7.6 5.7 4.2 3.8",
               "greedy1": "0.19 0.092 0.069 0.067 6.0 4.1 3.2 3.2",
               "greedy": "0.16 0.079 0.061 0.061 6.0 4.2 3.3 2.9",
               "coordinate": "0.16 0.071 0.058 0.058 6.3 4.0 3.2 2.8",
               "anneal": "0.098 0.046 0.040 0.045 6.0 4.3 3.2 2.7"}
KEY = ["level", "n", "seed", "half"]
VALUES = ["mismatch", "lnmed_R2", "lnmed_R4", "lnmed_R8", "disp_R2", "disp_R4", "disp_R8"]


def two_digits(v: float) -> str:
    """Two significant digits, zeros kept (0.040, 0.50)."""
    v = float(f"{v:.2g}")
    return f"{v:.{max(0, 1 - int(np.floor(np.log10(abs(v)))))}f}"


def span(values, fmt="{:.1f}") -> str:
    values = np.asarray(values, dtype=float).ravel()
    return fmt.format(values.min()) + " to " + fmt.format(values.max())


def pairs(split: pd.DataFrame, level: str, n: int) -> pd.DataFrame:
    """Difference of the log medians of the two halves, by split."""
    g = split[(split.level == level) & (split.n == n)]
    a, b = g[g.half == "A"].set_index("seed"), g[g.half == "B"].set_index("seed")
    j = a.merge(b, left_index=True, right_index=True, how="inner", suffixes=("_a", "_b")).sort_index()
    return pd.DataFrame({f"d{R}": j[f"lnmed_R{R}_a"] - j[f"lnmed_R{R}_b"] for R in (2, 4, 8)})


def report(out: Path) -> None:
    split = pd.read_csv(out / "split.csv")
    print(f"=== {out / 'split.csv'}: {len(split)} suites ===")
    missing = [f"{level} n = {n}" for level in LEVELS for n in SIZES if len(pairs(split, level, n)) == 0]
    if missing:
        print("Incomplete: no pairs of suites for " + "; ".join(missing) + ".  No table for this folder.")
        return
    mis = pd.DataFrame(index=LEVELS, columns=SIZES, dtype=float)
    med = pd.DataFrame(index=LEVELS, columns=SIZES, dtype=float)
    err = {R: pd.DataFrame(index=LEVELS, columns=SIZES, dtype=float) for R in (2, 4, 8)}
    count = {}
    for level in LEVELS:
        for n in SIZES:
            g = split[(split.level == level) & (split.n == n)]
            d = pairs(split, level, n)
            count[(level, n)] = len(d)
            mis.loc[level, n] = g.mismatch.median()
            med.loc[level, n] = 100 * np.exp(g.lnmed_R4.mean())
            for R in (2, 4, 8):
                err[R].loc[level, n] = np.sqrt(np.mean(d[f"d{R}"] ** 2) / 2)
    e4 = err[4]

    print("\nTABLE 4 (R = 4).  Mismatch: median of Eq. (1) over the suites.  Error: 100 * sqrt(mean(d^2) / 2),")
    print("d = difference of the log median drift of the two suites of a pair.")
    print(f"{'Selection':46s}{'pairs':>6s} | mismatch, n = 10, 20, 30, 40 | error %, n = 10, 20, 30, 40 | as in the paper")
    agree = total = 0
    for level in LEVELS:
        cells = [two_digits(mis.loc[level, n]) for n in SIZES] + [f"{100 * e4.loc[level, n]:.1f}" for n in SIZES]
        printed = PAPER_TABLE[level].split()
        same = [c == p for c, p in zip(cells, printed)]
        agree += sum(same); total += len(same)
        note = "yes" if all(same) else "NO, paper has " + PAPER_TABLE[level]
        assert len({count[(level, n)] for n in SIZES}) == 1, "the number of pairs differs between suite sizes"
        print(f"{ROW_NAME[level]:46s}{count[(level, 10)]:6d} | " + " ".join(f"{c:>6s}" for c in cells[:4]) + " | "
              + " ".join(f"{c:>5s}" for c in cells[4:]) + f" | {note}")
    print(f"Values equal to those printed in the paper: {agree} of {total}")

    searched = e4.loc[SEARCHED].mean()            # mean error of the four searches, by suite size
    print("\nTEXT OF SECTION 5.6, last paragraph (R = 4 unless noted; ranges are over the four suite sizes)")
    print("Random suites: median drift above that of the default search by "
          + span(100 * (med.loc["random"] / med.loc["anneal"] - 1)) + ' %          | paper: "27 to 28%"')
    print("Random suites: error over the mean error of the four searches: "
          + span(e4.loc["random"] / searched, "{:.2f}") + '          | paper: "2.1 to 2.3 times"')
    both = ["matched", "matched_opt"]
    print("Matched without a search (both rows): median drift above the default search by "
          + span(100 * (med.loc[both] / med.loc["anneal"] - 1)) + ' %  | paper: "2 to 4%"')
    print("Matched without a search (both rows): error above the mean of the four searches by "
          + span(100 * (e4.loc[both] / searched - 1), "{:.0f}") + ' %  | paper: "15 to 37% more error"')
    ratio = mis.loc["greedy1"] / mis.loc["anneal"]
    print("Mismatch of one greedy sweep over that of the default search, n = 10, 20, 30, 40: "
          + ", ".join(f"{v:.2f}" for v in ratio) + '  | paper: "1.7 to 2.0 times" for 10 to 30 records')
    print("Error, one greedy sweep against the default search, %, n = 10, 20, 30: "
          + ", ".join(f"{100 * e4.loc['greedy1', n]:.1f} / {100 * e4.loc['anneal', n]:.1f}" for n in (10, 20, 30))
          + '  | paper: "gave the same error"')
    root = np.sqrt(np.array(SIZES, dtype=float))
    for R, quoted in ((4, "0.18"), (8, "0.18"), (2, "0.15")):
        c = err[R].loc[SEARCHED].to_numpy(dtype=float) * root
        print(f"Error times sqrt(n), R = {R}: mean of the four searches by suite size "
              + ", ".join(f"{v:.3f}" for v in c.mean(axis=0)) + f"; all 16 values {span(c, '{:.3f}')}, mean {c.mean():.3f}"
              + f'  | paper: "about {quoted}/sqrt(n)"')
    print("n = 40: error after CD and after the default search against one greedy sweep: "
          + f"{100 * (e4.loc['coordinate', 40] / e4.loc['greedy1', 40] - 1):+.1f} % and "
          + f"{100 * (e4.loc['anneal', 40] / e4.loc['greedy1', 40] - 1):+.1f} %" + '  | paper: "10 and 15% below"')

    print("\nPAIRED DIFFERENCES: mean of d^2 after one greedy sweep minus mean of d^2 after the other search, over the")
    print("splits that both have; 90% interval from 10,000 bootstrap resamples of the splits.")
    print('Paper: for 40 records "the 90% bootstrap intervals of the paired differences exclude zero".')
    rng = np.random.default_rng(2026)
    for n in SIZES:
        d1 = pairs(split, "greedy1", n).d4
        for other in ("coordinate", "anneal"):
            d2 = pairs(split, other, n).d4
            common = d1.index.intersection(d2.index)
            diff = (d1.loc[common] ** 2 - d2.loc[common] ** 2).to_numpy()
            boot = diff[rng.integers(0, len(diff), size=(10000, len(diff)))].mean(axis=1)
            lo, hi = np.percentile(boot, [5, 95])
            verdict = "excludes zero" if lo > 0 or hi < 0 else "includes zero"
            print(f"  n = {n}, one greedy sweep minus {ROW_NAME[other].split(' (')[0]:23s}: {diff.mean():+.2e}"
                  f"  [{lo:+.2e}, {hi:+.2e}]  {verdict}  ({len(common)} splits)")

    summary = out / "summary_split.csv"
    if summary.exists():   # written by 03_summarize.py from the same rows: the two must agree
        s = pd.read_csv(summary).set_index(["level", "n"])
        worst = max(max(abs(mis.loc[level, n] / s.loc[(level, n), "mismatch_median"] - 1),
                        abs(e4.loc[level, n] / s.loc[(level, n), "err_lnmed_R4"] - 1)) for level in LEVELS for n in SIZES)
        print(f"\nLargest relative difference from {summary.name} (03_summarize.py): {worst:.1e}")


def compare(a: Path, b: Path) -> None:
    x, y = pd.read_csv(a / "split.csv").set_index(KEY), pd.read_csv(b / "split.csv").set_index(KEY)
    common = x.index.intersection(y.index)
    print(f"\n=== rows of {a} against {b} ===")
    print(f"suites: {len(x)} and {len(y)}; in both: {len(common)}; only in the first: {len(x.index.difference(y.index))}; "
          f"only in the second: {len(y.index.difference(x.index))}")
    dx = (x.loc[common, VALUES] - y.loc[common, VALUES]).abs()
    differ = dx.max(axis=1) > 0
    print(f"suites with any stored value different: {int(differ.sum())}; largest absolute difference: {dx.to_numpy().max():.1e}")
    if differ.any():
        by = dx[differ].reset_index().groupby("level").size()
        print("  by selection: " + ", ".join(f"{k} {v}" for k, v in by.items()))
        print("  largest difference in mismatch %.1e, in the log median at R = 4 %.1e" % (dx.mismatch.max(), dx.lnmed_R4.max()))


if __name__ == "__main__":
    report(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        report(Path(sys.argv[2]))
        compare(Path(sys.argv[1]), Path(sys.argv[2]))
