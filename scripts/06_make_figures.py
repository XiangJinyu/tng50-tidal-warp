"""
Phase 5.1: Publication-Quality Figure Generation

Creates all main figures for the paper:
Fig 1: Warp incidence rate vs stellar mass and tidal environment
Fig 2: Warp amplitude vs combined tidal parameter (key correlation)
Fig 3: Feature importance comparison
Fig 4: Warped vs Non-warped galaxy property distributions
Fig 5: Stellar vs Gas warp comparison
Fig 6: Warp type demographics
"""

import os
import sys
import json
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats as sp_stats

# Style
plt.style.use("default")
plt.rcParams.update(
    {
        "font.size": 11,
        "font.family": "serif",
        "axes.linewidth": 1.2,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# Paths
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
os.makedirs(FIG_DIR, exist_ok=True)

# Load data
with open(os.path.join(DATA_DIR, "sample_catalog.json")) as f:
    catalog = json.load(f)
galaxies = catalog["galaxies"]

with open(os.path.join(RESULTS_DIR, "RESULTS.json")) as f:
    results = json.load(f)

# Extract arrays
log_M_star = np.array([g["log_M_star"] for g in galaxies])
A1_max = np.array([g["warp"]["A1_max"] for g in galaxies])
A1_gas = np.array([g["warp"]["A1_max_gas"] for g in galaxies])
is_warped = np.array([g["warp"]["is_warped"] for g in galaxies])
warp_type = np.array([g["warp"]["warp_type"] for g in galaxies])
Q_tidal = np.array([g["Q_tidal"] for g in galaxies])
log_Q = np.log10(np.clip(Q_tidal, 1e-10, None))
disk_halo_angle = np.array([g["disk_halo_angle_deg"] for g in galaxies])
halo_c_over_a = np.array([g["halo_c_over_a"] for g in galaxies])
n_sat = np.array([g["n_satellites"] for g in galaxies])
t_peri = np.array([g["t_last_pericenter_gyr"] for g in galaxies])
M_star = np.array([g["M_star"] for g in galaxies])
m_peri = np.array([g["m_last_pericenter"] for g in galaxies])
R_half = np.array([g["R_half_star"] for g in galaxies])

# Combined tidal
tidal_combined = Q_tidal.copy()
recent = t_peri < 4.0
tidal_combined[recent] += (m_peri[recent] / M_star[recent]) * np.exp(
    -t_peri[recent] / 2.0
)
log_tidal = np.log10(np.clip(tidal_combined, 1e-10, None))

# Colors
C_WARPED = "#E24A33"
C_NONWARPED = "#348ABD"
C_S = "#E24A33"
C_U = "#988ED5"
C_FLAT = "#8EBA42"
C_COMPLEX = "#FBC15E"


# =============================================
# Figure 1: Warp Incidence Rate
# =============================================


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): Warp fraction vs stellar mass
    mass_bins = np.arange(10.0, 11.65, 0.25)
    fracs, errs, centers = [], [], []
    for i in range(len(mass_bins) - 1):
        mask = (log_M_star >= mass_bins[i]) & (log_M_star < mass_bins[i + 1])
        n = np.sum(mask)
        if n > 5:
            f = np.mean(is_warped[mask])
            e = np.sqrt(f * (1 - f) / n)
            fracs.append(f)
            errs.append(e)
            centers.append(0.5 * (mass_bins[i] + mass_bins[i + 1]))

    ax1.errorbar(
        centers,
        fracs,
        yerr=errs,
        fmt="o-",
        color=C_WARPED,
        capsize=4,
        markersize=8,
        linewidth=2,
        label="TNG50",
    )
    ax1.axhspan(0.5, 0.7, alpha=0.15, color="gray", label="Observed (G-R+02)")
    ax1.set_xlabel(r"$\log\,(M_\star / M_\odot)$")
    ax1.set_ylabel("Warp fraction")
    ax1.set_ylim(0, 1)
    ax1.set_xlim(9.9, 11.6)
    ax1.legend(fontsize=10)
    ax1.set_title("(a) Warp incidence vs. stellar mass")

    # Panel (b): Warp fraction vs tidal parameter
    Q_pcts = np.percentile(log_Q[np.isfinite(log_Q)], np.linspace(0, 100, 6))
    fracs_q, errs_q, centers_q = [], [], []
    for i in range(len(Q_pcts) - 1):
        mask = (log_Q >= Q_pcts[i]) & (log_Q < Q_pcts[i + 1]) & np.isfinite(log_Q)
        n = np.sum(mask)
        if n > 5:
            f = np.mean(is_warped[mask])
            e = np.sqrt(f * (1 - f) / n)
            fracs_q.append(f)
            errs_q.append(e)
            centers_q.append(0.5 * (Q_pcts[i] + Q_pcts[i + 1]))

    ax2.errorbar(
        centers_q,
        fracs_q,
        yerr=errs_q,
        fmt="s-",
        color="#348ABD",
        capsize=4,
        markersize=8,
        linewidth=2,
    )
    ax2.set_xlabel(r"$\log\,Q_{\rm tidal}$")
    ax2.set_ylabel("Warp fraction")
    ax2.set_ylim(0, 1)
    ax2.set_title("(b) Warp incidence vs. tidal strength")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_warp_incidence.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig1_warp_incidence.png"))
    plt.close(fig)
    print("  Fig 1: Warp incidence rate saved")


# =============================================
# Figure 2: Warp Amplitude vs Tidal Parameter
# =============================================


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): A1 vs Q_tidal scatter
    valid = np.isfinite(log_tidal) & (A1_max > 0)
    log_A = np.log10(np.clip(A1_max, 1e-3, None))

    sc = ax1.scatter(
        log_tidal[valid & is_warped],
        log_A[valid & is_warped],
        c=log_M_star[valid & is_warped],
        cmap="viridis",
        s=20,
        alpha=0.6,
        edgecolors="none",
        label="Warped",
    )
    ax1.scatter(
        log_tidal[valid & ~is_warped],
        log_A[valid & ~is_warped],
        c="gray",
        s=10,
        alpha=0.3,
        edgecolors="none",
        label="Non-warped",
    )

    # Running median
    x_sort = np.sort(log_tidal[valid])
    window = len(x_sort) // 8
    x_med, y_med = [], []
    for i in range(0, len(x_sort) - window, window // 2):
        x_win = log_tidal[valid]
        mask_win = (x_win >= x_sort[i]) & (
            x_win < x_sort[min(i + window, len(x_sort) - 1)]
        )
        if np.sum(mask_win) > 5:
            x_med.append(np.median(x_win[mask_win]))
            y_med.append(np.median(log_A[valid][mask_win]))
    ax1.plot(x_med, y_med, "r-", linewidth=3, label="Running median")

    # Correlation annotation
    rho = results["correlations"]["Combined tidal vs Warp amplitude"]["spearman_r"]
    pval = results["correlations"]["Combined tidal vs Warp amplitude"]["p_value"]
    ax1.text(
        0.05,
        0.95,
        f"$\\rho = {rho:.3f}$\n$p = {pval:.1e}$",
        transform=ax1.transAxes,
        fontsize=11,
        va="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    cbar = fig.colorbar(sc, ax=ax1, label=r"$\log\,(M_\star / M_\odot)$")
    ax1.set_xlabel(r"$\log\,Q_{\rm tidal,combined}$")
    ax1.set_ylabel(r"$\log\,(A_{1,\rm max}$ / kpc)")
    ax1.legend(fontsize=9, loc="lower right")
    ax1.set_title("(a) Warp amplitude vs. tidal strength")

    # Panel (b): A1 vs time since last pericenter
    valid_t = np.isfinite(t_peri) & (t_peri < 20) & (A1_max > 0)
    colors_t = ["#E24A33" if w else "#348ABD" for w in is_warped[valid_t]]

    ax2.scatter(
        t_peri[valid_t], A1_max[valid_t], c=colors_t, s=15, alpha=0.5, edgecolors="none"
    )

    # Binned median
    t_bins = np.linspace(0, 10, 8)
    for i in range(len(t_bins) - 1):
        m = valid_t & (t_peri >= t_bins[i]) & (t_peri < t_bins[i + 1])
        if np.sum(m) > 5:
            ax2.plot(
                0.5 * (t_bins[i] + t_bins[i + 1]),
                np.median(A1_max[m]),
                "ko",
                markersize=10,
                zorder=5,
            )

    ax2.set_xlabel(r"Time since last pericenter [Gyr]")
    ax2.set_ylabel(r"$A_{1,\rm max}$ [kpc]")
    ax2.set_title("(b) Warp amplitude vs. interaction recency")
    ax2.set_yscale("log")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_warp_vs_tidal.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig2_warp_vs_tidal.png"))
    plt.close(fig)
    print("  Fig 2: Warp vs tidal correlation saved")


# =============================================
# Figure 3: Feature Importance
# =============================================


def make_fig3():
    fig, ax = plt.subplots(figsize=(8, 6))

    # Use permutation importance
    perm_data = results["feature_importance"]["permutation"]
    names = list(perm_data.keys())
    means = [perm_data[n]["mean"] for n in names]
    stds = [perm_data[n]["std"] for n in names]

    # Sort
    sorted_idx = np.argsort(means)
    names_sorted = [names[i] for i in sorted_idx]
    means_sorted = [means[i] for i in sorted_idx]
    stds_sorted = [stds[i] for i in sorted_idx]

    # Pretty labels
    label_map = {
        "R_half": r"$R_{1/2,\star}$",
        "log_tidal_combined": r"$\log\,Q_{\rm tidal,comb}$",
        "disk_halo_angle": r"$\theta_{\rm disk-halo}$",
        "log_t_last_peri": r"$\log\,t_{\rm peri}$",
        "log_Q_tidal": r"$\log\,Q_{\rm tidal}$",
        "DT_ratio": "D/T",
        "log_M_star": r"$\log\,M_\star$",
        "halo_b_over_a": r"$b/a_{\rm halo}$",
        "theta_max": r"$\Theta_{\rm max}$",
        "f_gas": r"$f_{\rm gas}$",
        "halo_asphericity": r"$1-c/a_{\rm halo}$",
        "halo_c_over_a": r"$c/a_{\rm halo}$",
        "log_M_halo": r"$\log\,M_{\rm halo}$",
        "n_satellites": r"$N_{\rm sat}$",
    }
    labels = [label_map.get(n, n) for n in names_sorted]

    colors = [
        "#E24A33"
        if "tidal" in n or "peri" in n or "sat" in n
        else "#348ABD"
        if "halo" in n or "disk_halo" in n
        else "#8EBA42"
        for n in names_sorted
    ]

    y_pos = np.arange(len(names_sorted))
    ax.barh(
        y_pos,
        means_sorted,
        xerr=stds_sorted,
        color=colors,
        alpha=0.8,
        edgecolor="black",
        linewidth=0.5,
        capsize=3,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Permutation Importance (decrease in R²)")
    ax.set_title(
        f"Feature Importance for Warp Amplitude Prediction\n"
        f"(Random Forest, CV R² = {results['feature_importance']['rf_r2_cv']:.3f})"
    )

    # Legend for colors
    from matplotlib.patches import Patch

    legend_elements = [
        Patch(facecolor="#E24A33", label="Tidal environment"),
        Patch(facecolor="#348ABD", label="Halo properties"),
        Patch(facecolor="#8EBA42", label="Galaxy properties"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_feature_importance.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig3_feature_importance.png"))
    plt.close(fig)
    print("  Fig 3: Feature importance saved")


# =============================================
# Figure 4: Warped vs Non-Warped Distributions
# =============================================


def make_fig4():
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    props = [
        ("log_M_star", r"$\log\,(M_\star / M_\odot)$", log_M_star),
        ("log_Q_tidal", r"$\log\,Q_{\rm tidal}$", log_Q),
        ("n_sat", r"$N_{\rm satellites}$", n_sat),
        ("disk_halo_angle", r"$\theta_{\rm disk-halo}$ [deg]", disk_halo_angle),
        ("halo_c_over_a", r"$c/a_{\rm halo}$", halo_c_over_a),
        ("t_peri", r"$t_{\rm last\ pericenter}$ [Gyr]", np.clip(t_peri, 0, 10)),
    ]

    for ax, (key, label, vals) in zip(axes.flatten(), props):
        v_w = vals[is_warped & np.isfinite(vals)]
        v_nw = vals[~is_warped & np.isfinite(vals)]

        bins = np.linspace(
            np.percentile(np.concatenate([v_w, v_nw]), 1),
            np.percentile(np.concatenate([v_w, v_nw]), 99),
            25,
        )

        ax.hist(
            v_w,
            bins=bins,
            density=True,
            alpha=0.6,
            color=C_WARPED,
            label="Warped",
            edgecolor="white",
            linewidth=0.5,
        )
        ax.hist(
            v_nw,
            bins=bins,
            density=True,
            alpha=0.6,
            color=C_NONWARPED,
            label="Non-warped",
            edgecolor="white",
            linewidth=0.5,
        )

        # KS test
        ks, p = sp_stats.ks_2samp(v_w, v_nw)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        ax.text(
            0.95,
            0.95,
            f"KS p={p:.1e}\n({sig})",
            transform=ax.transAxes,
            fontsize=9,
            va="top",
            ha="right",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8),
        )

        ax.set_xlabel(label)
        ax.set_ylabel("Normalized density")
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle(
        "Properties of Warped vs. Non-Warped Disk Galaxies", fontsize=14, y=1.02
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_warped_vs_nonwarped.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig4_warped_vs_nonwarped.png"))
    plt.close(fig)
    print("  Fig 4: Warped vs non-warped distributions saved")


# =============================================
# Figure 5: Stellar vs Gas Warp
# =============================================


def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Panel (a): A1_star vs A1_gas
    valid = (A1_max > 0.01) & (A1_gas > 0.01)
    ax1.scatter(
        A1_max[valid & is_warped],
        A1_gas[valid & is_warped],
        c=C_WARPED,
        s=15,
        alpha=0.5,
        label="Warped",
    )
    ax1.scatter(
        A1_max[valid & ~is_warped],
        A1_gas[valid & ~is_warped],
        c=C_NONWARPED,
        s=10,
        alpha=0.3,
        label="Non-warped",
    )

    lim = [0.01, max(A1_max.max(), A1_gas.max()) * 1.2]
    ax1.plot(lim, lim, "k--", alpha=0.5, label="1:1")
    ax1.plot(
        lim, [l * 1.23 for l in lim], "r--", alpha=0.5, label=r"$\times$1.23 (median)"
    )
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel(r"Stellar warp $A_{1,\star}$ [kpc]")
    ax1.set_ylabel(r"Gas warp $A_{1,\rm gas}$ [kpc]")
    ax1.legend(fontsize=9)
    ax1.set_title("(a) Gas vs. stellar warp amplitude")

    # Annotate correlation
    rho = results["stellar_vs_gas"]["correlation_r"]
    ax1.text(
        0.05,
        0.92,
        f"$\\rho = {rho:.3f}$",
        transform=ax1.transAxes,
        fontsize=11,
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    # Panel (b): Gas/Stellar ratio vs gas fraction
    f_gas = np.array([g["f_gas"] for g in galaxies])
    ratio = A1_gas / np.clip(A1_max, 0.01, None)

    ax2.scatter(
        f_gas[is_warped], ratio[is_warped], c=C_WARPED, s=20, alpha=0.5, label="Warped"
    )
    ax2.scatter(
        f_gas[~is_warped],
        ratio[~is_warped],
        c=C_NONWARPED,
        s=10,
        alpha=0.3,
        label="Non-warped",
    )
    ax2.axhline(1.0, color="k", ls="--", alpha=0.5)
    ax2.set_xlabel(r"Gas fraction $f_{\rm gas}$")
    ax2.set_ylabel(r"$A_{1,\rm gas} / A_{1,\star}$")
    ax2.set_title("(b) Gas-to-stellar warp ratio vs. gas fraction")
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 3)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig5_stellar_vs_gas_warp.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig5_stellar_vs_gas_warp.png"))
    plt.close(fig)
    print("  Fig 5: Stellar vs gas warp saved")


# =============================================
# Figure 6: Warp Type Demographics
# =============================================


def make_fig6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # Panel (a): Pie chart of warp types
    types = ["S", "U", "complex", "flat"]
    counts = [np.sum(warp_type == t) for t in types]
    colors = [C_S, C_U, C_COMPLEX, C_FLAT]
    labels = [
        f"{t}\n({ct}, {ct / len(warp_type) * 100:.0f}%)"
        for t, ct in zip(["S-type", "U-type", "Complex", "Flat"], counts)
    ]

    wedges, texts, autotexts = ax1.pie(
        counts,
        labels=labels,
        colors=colors,
        autopct="",
        startangle=90,
        wedgeprops=dict(width=0.7, edgecolor="white"),
    )
    ax1.set_title("(a) Warp morphology distribution")

    # Panel (b): A1 distribution by type
    for wt, color, label in zip(
        ["S", "U", "complex", "flat"], colors, ["S-type", "U-type", "Complex", "Flat"]
    ):
        mask = warp_type == wt
        if np.sum(mask) > 3:
            vals = A1_max[mask]
            vals = vals[vals > 0]
            if len(vals) > 0:
                ax2.hist(
                    np.log10(vals),
                    bins=20,
                    density=True,
                    alpha=0.5,
                    color=color,
                    label=f"{label} (N={np.sum(mask)})",
                    edgecolor="white",
                )

    ax2.set_xlabel(r"$\log\,(A_{1,\rm max}$ / kpc)")
    ax2.set_ylabel("Normalized density")
    ax2.legend(fontsize=9)
    ax2.set_title("(b) Warp amplitude by type")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig6_warp_demographics.pdf"))
    fig.savefig(os.path.join(FIG_DIR, "fig6_warp_demographics.png"))
    plt.close(fig)
    print("  Fig 6: Warp demographics saved")


# =============================================
# Main
# =============================================

if __name__ == "__main__":
    print("Generating publication figures...")
    print()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"\nAll figures saved to: {FIG_DIR}/")
    print(f"Files: {os.listdir(FIG_DIR)}")
