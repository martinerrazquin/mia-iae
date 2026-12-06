"""Plot CIFAR-100 competition results from evaluar.py --json."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
BLUE, GRAY = "#1768AC", "#A7ADB5"


def load_results(directory, rules):
    bronze = rules["niveles"][0]  # Same convention as evaluar.compite (first level).
    if bronze["nombre"].casefold() != "bronce":
        raise ValueError("Expected Bronce as the first level in reglas.json")
    rows = []
    for path in sorted(directory.rglob("*.json")):
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
            if r.get("errores"):
                raise ValueError("evaluation reported errors")
            weights = float(r["pesos_bytes"])
            macs = float(r["macs"])
            ram = float(r["pico_activaciones_bytes"])
            acc = float(r["acc_int8"])
            if not all(math.isfinite(v) and v >= 0 for v in (weights, macs, ram, acc)) or acc > 1:
                raise ValueError("invalid metrics")
            x = weights / rules["base_bytes"]
            y = macs / rules["base_macs"]
            score = (x + y) / 2
            eligible = (weights <= bronze["pesos_max"] and ram <= bronze["activ_max"]
                        and macs <= bronze["macs_max"] and acc >= bronze["acc_min"])
            if ("compite" in r and r["compite"] != eligible) or (
                r.get("score") is not None and not math.isclose(float(r["score"]), score, abs_tol=1e-9)
            ):
                print(f"Warning: {path}: stored score/eligibility differs from current rules", file=sys.stderr)
            rows.append(dict(name=Path(r["modelo"]).stem, weights=x, macs=y,
                             score=score, acc=acc, eligible=eligible))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"Skipping {path}: {exc}", file=sys.stderr)
    return rows


def pareto(rows, x, y, maximize_y=False):
    """Minimize x, and minimize (or maximize) y. Exact ties are non-dominated."""
    sign = -1 if maximize_y else 1
    points = sorted({(r[x], sign * r[y]) for r in rows})
    frontier = []
    best_y = math.inf
    for a, b in points:
        if b < best_y:
            frontier.append((a, sign * b))
            best_y = b
    return frontier


def plot(rows, rules, output, *, competition, labels=False):
    x, y = ("weights", "macs") if competition else ("score", "acc")
    eligible = [r for r in rows if r["eligible"]]
    rejected = [r for r in rows if not r["eligible"]]
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    for subset, color, label in [(rejected, GRAY, "Not eligible"),
                                 (eligible, BLUE, "Eligible (Bronce)")]:
        if subset:
            ax.scatter([r[x] for r in subset], [r[y] for r in subset],
                       c=color, s=45, alpha=0.85, edgecolors="white", linewidths=0.5,
                       label=label, zorder=3)
    for subset, color, style, label in [
        (rows, GRAY, "--", "Global Pareto frontier"),
        (eligible, BLUE, "-", "Eligible Pareto frontier"),
    ]:
        frontier = pareto(subset, x, y, maximize_y=not competition)
        if frontier:
            ax.plot(*zip(*frontier), color=color, ls=style, lw=1.7, marker="o",
                    markersize=7, markerfacecolor="none", label=label, zorder=4)

    leaders = []
    if eligible:
        # Official tie-break: score to 4 decimals, then higher INT8 accuracy.
        # Submission time is not in the JSON, so unresolved ties remain highlighted.
        rank = lambda r: (round(r["score"], 4), -r["acc"])
        best_rank = min(map(rank, eligible))
        leaders = [r for r in eligible if rank(r) == best_rank]
        ax.scatter([r[x] for r in leaders], [r[y] for r in leaders],
                   marker="*", s=190, c="#E69F00", edgecolors="#543D00", linewidths=0.7,
                   label="Best ranked" if len(leaders) == 1 else "Best ranked (tie)", zorder=6)

    if competition:
        ax.set(xlabel="Weight size / baseline (%)", ylabel="MACs / baseline (%)",
               title="Competition Pareto frontier · CIFAR-100", xlim=(0, None), ylim=(0, None))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        # Isolines of S = (x + y) / 2. A square data aspect makes slopes -1 visually.
        ax.set_aspect("equal", adjustable="box")
        xmax, ymax = ax.get_xlim()[1], ax.get_ylim()[1]
        levels = MaxNLocator(nbins=6).tick_values(0, (xmax + ymax) / 2)
        for i, s in enumerate(v for v in levels if 0 < 2*v < xmax + ymax):
            lo, hi = max(0, 2*s - ymax), min(xmax, 2*s)
            ax.plot([lo, hi], [2*s-lo, 2*s-hi], color="#9BA4B0", lw=0.8, ls=":",
                    zorder=1, label="Equal-score lines" if i == 0 else None)
            # Position each score label slightly inside the plot.
            a = lo + 0.22 * (hi - lo)
            ax.annotate(f"S={s:.3f}", (a, 2*s-a), fontsize=7, color="#657080",
                        rotation=-45, ha="left", va="bottom", clip_on=True)
    else:
        acc_min = rules["niveles"][0]["acc_min"]
        ax.axhline(acc_min, color="#64748B", ls=":", lw=1.2,
                   label=f"Bronce accuracy ({acc_min:.0%})", zorder=1)
        ax.set(xlabel="Competition score (lower is better)", ylabel="INT8 accuracy (%)",
               title="Compression–accuracy Pareto frontier · CIFAR-100")
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    for r in rows if labels else leaders:
        ax.annotate(r["name"], (r[x], r[y]), xytext=(6, 7), textcoords="offset points",
                    fontsize=7, annotation_clip=True, clip_on=True, zorder=7)
    ax.grid(alpha=0.17, zorder=0)
    ax.legend(loc="best", fontsize=8, framealpha=0.94)
    fig.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resultados", type=Path, default=ROOT / "resultados")
    parser.add_argument("--reglas", type=Path, default=ROOT / "reglas.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--format", choices=("png", "svg", "pdf"), default="png")
    parser.add_argument("--labels", action="store_true", help="Label every model (may overlap)")
    args = parser.parse_args()
    rules = json.loads(args.reglas.read_text(encoding="utf-8"))
    rows = load_results(args.resultados, rules)
    if not rows:
        parser.error(f"No complete evaluation JSON files found in {args.resultados}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models: {len(rows)}; eligible: {sum(r['eligible'] for r in rows)}")
    for name, competition in [("pareto_competition", True), ("pareto_accuracy", False)]:
        plot(rows, rules, args.output_dir / f"{name}.{args.format}",
             competition=competition, labels=args.labels)


if __name__ == "__main__":
    main()
