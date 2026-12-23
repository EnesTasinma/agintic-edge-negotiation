"""Figures for the NVIDIA Sionna radio-link study (needs matplotlib, not Sionna).

    python3 scripts/make_sionna_figures.py results figures

Reads results/sionna/{bler-awgn-ls,bler-awgn-perfect,traces-summary}.json and
the agentnet runs in results/e5, writes figures/fig_sionna_{bler,links,results}.
"""

import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agentnet import analyze  # noqa: E402

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5,
                     "font.family": "serif"})

COLORS = ["#0072b2", "#009e73", "#e69f00", "#d55e00", "#cc79a7", "#56b4e9"]
SCENARIOS = [("near", "Near, LoS"), ("edge", "Indoor, cell edge"), ("drive", "Driving away")]
POLICIES = [
    ("local", "#7f7f7f", "Always local"),
    ("edge", "#e69f00", "Always edge"),
    ("cloud", "#56b4e9", "Always cloud"),
    ("heuristic", "#d55e00", "Queue-aware direct"),
    ("heuristic+ml", "#cc79a7", "Queue-aware direct + ML"),
    ("negotiate", "#009e73", "Negotiation"),
    ("negotiate+ml", "#0072b2", "Negotiation + ML"),
]


def load(name):
    path = os.path.join(RES, "sionna", name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name.replace(".pdf", ".png")), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(OUT, name))


def fig_bler():
    ls, perfect = load("bler-awgn-ls.json"), load("bler-awgn-perfect.json")
    if ls is None:
        return
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for i, (mcs, d) in enumerate(ls["mcs"].items()):
        c = COLORS[i % len(COLORS)]
        a = d["abstraction"]
        ax.semilogy(a["snr_db"], [max(v, 1e-4) for v in a["tbler"]], color=c, lw=1,
                    label=f"MCS {mcs} ({2 ** d['modulation_bits']}-QAM, R={d['coderate']:.2f})")
        pts = [p for p in d["simulated"] if p["tbler"] > 0]
        ax.semilogy([p["snr_db"] for p in pts], [p["tbler"] for p in pts], "o", color=c, ms=3)
        if perfect and mcs in perfect["mcs"]:
            pts = [p for p in perfect["mcs"][mcs]["simulated"] if p["tbler"] > 0]
            ax.semilogy([p["snr_db"] for p in pts], [p["tbler"] for p in pts], "o", ms=3,
                        mfc="none", color=c)
    ax.plot([], [], "k-", lw=1, label="PHY abstraction (system level)")
    ax.plot([], [], "ko", ms=3, mfc="none", label="PUSCH sim., perfect CSI")
    ax.plot([], [], "ko", ms=3, label="PUSCH sim., LS channel est.")
    ax.set_ylim(1e-3, 1.2)
    ax.set_xlabel("SNR per resource element [dB]")
    ax.set_ylabel("Transport block error rate")
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    ax.legend(loc="lower left", fontsize=5.2, ncol=1, framealpha=0.9)
    fig.tight_layout()
    save(fig, "fig_sionna_bler.pdf")


def fig_links():
    s = load("traces-summary.json")
    if s is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), sharey=False)
    for ax, direction in zip(axes, ("up", "down")):
        for i, (key, label) in enumerate(SCENARIOS):
            link = s["links"].get(f"{key}.{direction}")
            if not link:
                continue
            series = link["throughput_100ms_mbps"]
            # 1 s moving average for readability
            smooth = [sum(series[max(0, k - 9):k + 1]) / len(series[max(0, k - 9):k + 1])
                      for k in range(len(series))]
            t = [0.1 * (k + 1) for k in range(len(series))]
            ax.plot(t, smooth, color=COLORS[i], lw=1,
                    label=f"{label} (mean {link['mean_mbps']:.1f} Mbit/s)")
        ax.set_title(f"{'Uplink (phone to BS)' if direction == 'up' else 'Downlink'}")
        ax.set_xlabel("Time [s]")
        ax.set_ylabel("Throughput [Mbit/s], 1 s avg.")
        ax.grid(True, lw=0.3, alpha=0.5)
        ax.legend(fontsize=5.5, loc="lower left")
    fig.tight_layout()
    save(fig, "fig_sionna_links.pdf")


def fig_results():
    rows = []
    for p in sorted(glob.glob(os.path.join(RES, "e5", "*.csv"))):
        if not p.endswith("-samples.csv"):
            rows.extend(analyze.load(p))
    if not rows:
        return
    for r in rows:
        r["scenario"] = next((k for k, _ in SCENARIOS if f"-{k}." in r["trace"]), "?")
    table = analyze.summarize(rows, by=("scenario", "clients", "policy"))
    clients = max(r["clients"] for r in table)
    cell = {(r["scenario"], r["policy"]): r for r in table if r["clients"] == clients}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2))
    width = 0.8 / len(POLICIES)
    for ax, metric, ylabel, scale in (
            (axes[0], "miss_rate", "Deadline miss rate [%]", 100),
            (axes[1], "p95_ms", "p95 latency [ms]", 1)):
        for j, (pol, color, label) in enumerate(POLICIES):
            xs, ys, err = [], [], []
            for i, (key, _) in enumerate(SCENARIOS):
                r = cell.get((key, pol))
                if r:
                    xs.append(i - 0.4 + width * (j + 0.5))
                    ys.append(r[metric] * scale)
                    err.append(r["miss_sd"] * 100 if metric == "miss_rate" else 0)
            ax.bar(xs, ys, width, color=color, label=label,
                   yerr=err if metric == "miss_rate" else None, error_kw={"lw": 0.5})
        ax.set_xticks(range(len(SCENARIOS)), [lab for _, lab in SCENARIOS])
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", lw=0.3, alpha=0.5)
    axes[0].set_title(f"{clients} phones, 500 ms deadline")
    axes[1].set_title("Tail latency")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=6,
               bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "fig_sionna_results.pdf")
    with open(os.path.join(OUT, "sionna_summary.json"), "w") as f:
        json.dump(table, f, indent=2, default=float)


if __name__ == "__main__":
    fig_bler()
    fig_links()
    fig_results()
