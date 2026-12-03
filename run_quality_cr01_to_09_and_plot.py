# -*- coding: utf-8 -*-
"""
Quality experiment for CR = 0.30 ~ 0.95.

Test images:
    Cameraman
    Peppers
    Boat
    Baboon

Outputs:
    results_quality_cr03_to_095/
        final_quality_results_cr03_to_095.csv
        psnr_ssim_vs_cr_03_to_095.png
        psnr_ssim_vs_cr_03_to_095.tiff
        psnr_ssim_vs_cr_03_to_095.pdf

Run:
    python run_quality_cr03_to_095_and_plot.py
"""

from pathlib import Path
import csv
import time

import matplotlib.pyplot as plt
import numpy as np

import fdcs_dh_ref512 as base


# =========================================================
# 1. Experimental settings
# =========================================================

IMAGE_LIST = [
    ("Cameraman", r"E:\Dataset\cameraman.tif"),
    ("Peppers", r"E:\Dataset\Peppers.tiff"),
    ("Boat", r"E:\Dataset\boat.512.tiff"),
    ("Baboon", r"E:\Dataset\Baboon.tiff"),
]

# CR = 0.30 ~ 0.90，另外加入 0.95
CR_LIST = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95,
]

X0 = 0.123456
R = 3.99
SEED = 1234

FISTA_LAM = 2e-3
FISTA_ITERS = 400

OUT_DIR = Path(
    r"E:\Pythonxm\xuanzejiami\results_quality_cr03_to_095"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# 2. Plot styles
# =========================================================

PLOT_STYLE = {
    "Cameraman": {
        "color": "blue",
        "marker": "o",
        "label": "Cameraman",
    },
    "Peppers": {
        "color": "red",
        "marker": "s",
        "label": "Peppers",
    },
    "Boat": {
        "color": "limegreen",
        "marker": "^",
        "label": "Boat",
    },
    "Baboon": {
        "color": "black",
        "marker": "D",
        "label": "Baboon",
    },
}


# =========================================================
# 3. Single experiment
# =========================================================

def run_one_experiment(
    image_name: str,
    image_path: str,
    cr: float,
) -> dict:
    """
    Encrypt and decrypt one image under one compression ratio.
    """
    plain = base.read_gray_512(image_path)

    enc_start = time.perf_counter()

    Hc, Phi, key = base.encrypt(
        plain,
        cr=cr,
        x0=X0,
        r=R,
        seed=SEED,
    )

    enc_end = time.perf_counter()

    dec = base.decrypt(
        Hc,
        Phi,
        key,
        fista_lam=FISTA_LAM,
        fista_iters=FISTA_ITERS,
    )

    dec_end = time.perf_counter()

    psnr_value = float(base.psnr(plain, dec))
    ssim_value = float(base.ssim(plain, dec))

    return {
        "image": image_name,
        "image_path": image_path,
        "cr": cr,
        "psnr": psnr_value,
        "ssim": ssim_value,
        "encryption_time_sec": enc_end - enc_start,
        "decryption_time_sec": dec_end - enc_end,
        "total_time_sec": dec_end - enc_start,
        "status": "success",
        "error": "",
    }


# =========================================================
# 4. Batch experiments
# =========================================================

def run_all_experiments() -> list:
    rows = []

    print("=" * 85)
    print("Quality experiment: CR = 0.30 ~ 0.95")
    print("=" * 85)

    for image_name, image_path in IMAGE_LIST:
        print(f"\n[Image] {image_name}")

        if not Path(image_path).exists():
            print(f"[ERROR] Image not found: {image_path}")

            for cr in CR_LIST:
                rows.append({
                    "image": image_name,
                    "image_path": image_path,
                    "cr": cr,
                    "psnr": np.nan,
                    "ssim": np.nan,
                    "encryption_time_sec": np.nan,
                    "decryption_time_sec": np.nan,
                    "total_time_sec": np.nan,
                    "status": "failed",
                    "error": "Image file not found",
                })

            continue

        for cr in CR_LIST:
            print(f"  CR={cr:.2f}", end="")

            try:
                row = run_one_experiment(
                    image_name=image_name,
                    image_path=image_path,
                    cr=cr,
                )

                rows.append(row)

                print(
                    f" | PSNR={row['psnr']:.4f} dB"
                    f" | SSIM={row['ssim']:.6f}"
                    f" | Enc={row['encryption_time_sec']:.4f}s"
                    f" | Dec={row['decryption_time_sec']:.4f}s"
                )

            except Exception as exc:
                error_text = str(exc)

                print(f" | FAILED: {error_text}")

                rows.append({
                    "image": image_name,
                    "image_path": image_path,
                    "cr": cr,
                    "psnr": np.nan,
                    "ssim": np.nan,
                    "encryption_time_sec": np.nan,
                    "decryption_time_sec": np.nan,
                    "total_time_sec": np.nan,
                    "status": "failed",
                    "error": error_text,
                })

    return rows


# =========================================================
# 5. Save CSV
# =========================================================

def save_csv(rows: list, csv_path: Path) -> None:
    fieldnames = [
        "image",
        "image_path",
        "cr",
        "psnr",
        "ssim",
        "encryption_time_sec",
        "decryption_time_sec",
        "total_time_sec",
        "status",
        "error",
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)


# =========================================================
# 6. Axis helpers
# =========================================================

def finite_values(values):
    """
    Remove NaN and Inf values.
    """
    arr = np.asarray(values, dtype=np.float64)
    return arr[np.isfinite(arr)]


def calculate_axis_limits(values, default_min, default_max, margin_ratio=0.08):
    """
    Automatically determine reasonable y-axis limits.
    """
    valid = finite_values(values)

    if valid.size == 0:
        return default_min, default_max

    value_min = float(np.min(valid))
    value_max = float(np.max(valid))

    if abs(value_max - value_min) < 1e-12:
        margin = max(abs(value_max) * 0.05, 0.1)
    else:
        margin = (value_max - value_min) * margin_ratio

    lower = value_min - margin
    upper = value_max + margin

    return lower, upper


# =========================================================
# 7. Plot results
# =========================================================

def plot_results(rows: list):
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.5, 5.6),
        dpi=300,
    )

    ax_psnr, ax_ssim = axes

    all_psnr = []
    all_ssim = []

    for image_name, _ in IMAGE_LIST:
        image_rows = [
            row
            for row in rows
            if row["image"] == image_name
            and row["status"] == "success"
        ]

        image_rows = sorted(
            image_rows,
            key=lambda item: item["cr"],
        )

        if not image_rows:
            print(f"[WARNING] No valid data for {image_name}")
            continue

        x = np.array(
            [row["cr"] for row in image_rows],
            dtype=np.float64,
        )

        psnr_values = np.array(
            [row["psnr"] for row in image_rows],
            dtype=np.float64,
        )

        ssim_values = np.array(
            [row["ssim"] for row in image_rows],
            dtype=np.float64,
        )

        all_psnr.extend(psnr_values.tolist())
        all_ssim.extend(ssim_values.tolist())

        style = PLOT_STYLE[image_name]

        line_options = {
            "color": style["color"],
            "marker": style["marker"],
            "linestyle": "--",
            "linewidth": 1.8,
            "markersize": 7,
            "markerfacecolor": style["color"],
            "markeredgecolor": style["color"],
            "markeredgewidth": 0.8,
            "dashes": (4, 4),
            "label": style["label"],
        }

        ax_psnr.plot(
            x,
            psnr_values,
            **line_options,
        )

        ax_ssim.plot(
            x,
            ssim_values,
            **line_options,
        )

    # -----------------------------------------------------
    # X-axis
    # -----------------------------------------------------

    x_ticks = [
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
        0.90,
        0.95,
    ]

    x_tick_labels = [
        "0.3",
        "0.4",
        "0.5",
        "0.6",
        "0.7",
        "0.8",
        "0.9",
        "0.95",
    ]

    # -----------------------------------------------------
    # PSNR subplot
    # -----------------------------------------------------

    psnr_lower, psnr_upper = calculate_axis_limits(
        all_psnr,
        default_min=15,
        default_max=45,
        margin_ratio=0.10,
    )

    # 让刻度更加规整
    psnr_lower = np.floor(psnr_lower)
    psnr_upper = np.ceil(psnr_upper)

    ax_psnr.set_xlabel(
        "Low-frequency measurement rate (LFMR)",
        fontsize=14,
    )

    ax_psnr.set_ylabel(
        "PSNR (dB)",
        fontsize=14,
    )

    ax_psnr.set_xlim(0.285, 0.965)
    ax_psnr.set_ylim(psnr_lower, psnr_upper)

    ax_psnr.set_xticks(x_ticks)
    ax_psnr.set_xticklabels(
        x_tick_labels,
        fontsize=12,
    )

    # -----------------------------------------------------
    # SSIM subplot
    # -----------------------------------------------------

    ssim_lower, ssim_upper = calculate_axis_limits(
        all_ssim,
        default_min=0.4,
        default_max=1.0,
        margin_ratio=0.10,
    )

    ssim_lower = max(0.0, ssim_lower)
    ssim_upper = min(1.0, ssim_upper)

    ax_ssim.set_xlabel(
        "Low-frequency measurement rate (LFMR)",
        fontsize=14,
    )

    ax_ssim.set_ylabel(
        "SSIM",
        fontsize=14,
    )

    ax_ssim.set_xlim(0.285, 0.965)
    ax_ssim.set_ylim(ssim_lower, 1.0)

    ax_ssim.set_xticks(x_ticks)
    ax_ssim.set_xticklabels(
        x_tick_labels,
        fontsize=12,
    )

    # -----------------------------------------------------
    # Common style
    # -----------------------------------------------------

    for ax in axes:
        ax.grid(
            True,
            linestyle="-",
            linewidth=0.6,
            alpha=0.30,
        )

        ax.tick_params(
            axis="both",
            which="major",
            direction="in",
            length=5,
            width=1.0,
            labelsize=12,
            top=True,
            right=True,
        )

        for spine in ax.spines.values():
            spine.set_linewidth(1.0)

        ax.legend(
            loc="upper left",
            fontsize=11,
            frameon=True,
            fancybox=False,
            framealpha=1.0,
            edgecolor="black",
            borderpad=0.5,
            handlelength=2.6,
            handletextpad=0.6,
        )

    # -----------------------------------------------------
    # Subfigure labels
    # -----------------------------------------------------

    fig.text(
        0.275,
        0.035,
        "(a)",
        ha="center",
        va="center",
        fontsize=20,
    )

    fig.text(
        0.755,
        0.035,
        "(b)",
        ha="center",
        va="center",
        fontsize=20,
    )

    plt.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.97,
        bottom=0.17,
        wspace=0.18,
    )

    png_path = OUT_DIR / "psnr_ssim_vs_cr_03_to_095.png"
    tiff_path = OUT_DIR / "psnr_ssim_vs_cr_03_to_095.tiff"
    pdf_path = OUT_DIR / "psnr_ssim_vs_cr_03_to_095.pdf"

    plt.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.savefig(
        tiff_path,
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    return png_path, tiff_path, pdf_path


# =========================================================
# 8. Main
# =========================================================

def main():
    rows = run_all_experiments()

    csv_path = (
        OUT_DIR
        / "final_quality_results_cr03_to_095.csv"
    )

    save_csv(
        rows=rows,
        csv_path=csv_path,
    )

    png_path, tiff_path, pdf_path = plot_results(rows)

    print("\n" + "=" * 85)
    print("Finished.")
    print("Saved:")
    print(" ", csv_path)
    print(" ", png_path)
    print(" ", tiff_path)
    print(" ", pdf_path)
    print("=" * 85)


if __name__ == "__main__":
    main()