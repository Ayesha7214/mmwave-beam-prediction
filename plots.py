"""
plots.py - all figures. Every method has a fixed colour and marker so the
same method looks the same in every figure.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channel import dft_codebook, wide_codebook

STYLE = {   # method: (colour, marker)
    "Exhaustive search":       ("#257de0", "o"),
    "Hierarchical search":     ("#f47230", "s"),
    "Interpolation":           ("#00b894", "^"),
    "NN (RSRP only)":          ("#f2a600", "v"),
    "NN (RSRP + position)":    ("#6a4ce2", "D"),
    "NN (RSRP + position), trained with 2 m GPS noise": ("#ec4647", "P"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "figure.dpi": 150,
})


def line_panel(ax, x, results, metric, xlabel, ylabel, methods=None, xticklabels=None):
    """One panel: metric against x, one line per method."""
    for method in methods or STYLE:
        if method not in results:
            continue
        colour, marker = STYLE[method]
        ax.plot(x, [r[metric] for r in results[method]], color=colour, marker=marker,
                markersize=7, linewidth=2, label=method)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    if xticklabels is not None:
        ax.set_xticklabels(xticklabels, fontsize=9)


def save_two_panels(path, x, results, panels, xlabel, title, xticklabels=None, methods=None):
    """Two side-by-side panels sharing one legend. panels = [(metric, ylabel), ...]."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.0))
    for ax, (metric, ylabel) in zip(np.atleast_1d(axes), panels):
        line_panel(ax, x, results, metric, xlabel, ylabel, methods, xticklabels)
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 3), fontsize=9.5)
    fig.suptitle(title, color=INK)
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    fig.savefig(path)
    plt.close(fig)


def save_rate_bars(path, summary):
    """Effective rate of each method, labelled with its measurement overhead."""
    methods = [m for m in STYLE if m in summary]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    rates = [summary[m]["eff_rate"] for m in methods]
    bars = ax.barh(methods[::-1], rates[::-1], color=[STYLE[m][0] for m in methods[::-1]], height=0.6)
    for bar, m in zip(bars, methods[::-1]):
        s = summary[m]
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{s['eff_rate']:.2f}   ({s['overhead_beams']} beams measured)",
                va="center", fontsize=9.5, color=INK)
    ax.set_xlabel("Effective rate after beam-training overhead (bit/s/Hz)")
    ax.set_xlim(0, max(rates) * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_scenario(path, cfg):
    """Top view of the road, RSU, lanes, buildings, and two example beam patterns."""
    fig, ax = plt.subplots(figsize=(9, 4))
    L = cfg.road_half_length
    for y in cfg.lane_y:
        ax.plot([-L, L], [y, y], color=GRID, linewidth=6, solid_capstyle="butt")
    ax.plot([], [], color=GRID, linewidth=6, label="Lanes")
    sx, sy = zip(*cfg.scatterers)
    ax.scatter(sx, sy, marker="s", s=90, color=MUTED, label="Building reflectors")
    ax.scatter([0], [0], marker="^", s=140, color=INK, zorder=5, label="RSU (64-antenna array)")

    # example beam patterns, drawn as polar lobes from the RSU
    narrow, narrow_ang = dft_codebook(cfg.n_antennas, cfg.n_beams)
    wide, _ = wide_codebook(cfg.n_antennas, cfg.n_measured)
    th = np.linspace(-np.pi / 2, np.pi / 2, 721)
    from channel import steering_vector
    a = steering_vector(th, cfg.n_antennas)
    for beam, colour, name in [(wide[5], "#f47230", f"Wide probe beam (1 of {cfg.n_measured})"),
                               (narrow[44], "#257de0", f"Narrow data beam (1 of {cfg.n_beams})")]:
        g = np.abs(a @ beam.conj()) ** 2
        r = 70 * g / g.max()
        ax.plot(r * np.sin(th), r * np.cos(th), color=colour, linewidth=2, label=name)
    ax.set_xlim(-L - 5, L + 5)
    ax.set_ylim(-5, 80)
    ax.set_aspect("equal")
    ax.set_xlabel("Along the road, x (m)")
    ax.set_ylabel("Across, y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8.5, ncol=5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_training_curve(path, model):
    """Training loss and validation accuracy of the MLP per epoch (two panels)."""
    mlp = model.net[-1]
    epochs = np.arange(1, len(mlp.loss_curve_) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.4))
    ax1.plot(epochs, mlp.loss_curve_, color="#257de0", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss (cross-entropy)")
    ax2.plot(epochs, mlp.validation_scores_, color="#f47230", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation top-1 accuracy")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
