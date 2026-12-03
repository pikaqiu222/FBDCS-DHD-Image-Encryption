# -*- coding: utf-8 -*-
"""
Running time analysis for fdcs_dh_ref512.py

Images:
    Cameraman, Peppers, Boat, Baboon

Metrics:
    Encryption time
    Decryption time
    Total time

Output:
    results_runtime/runtime_each_run.csv
    results_runtime/runtime_summary.csv
    results_runtime/runtime_bar_chart.png
    results_runtime/runtime_bar_chart.tiff
    results_runtime/runtime_bar_chart.pdf

Run:
    python run_time_analysis.py
"""

import csv
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import fdcs_dh_ref512 as base


# =========================
# Experiment settings
# =========================

IMAGE_LIST = [
    ("Cameraman", r"E:\Dataset\cameraman.tif"),
    ("Peppers", r"E:\Dataset\Peppers.tiff"),
    ("Boat", r"E:\Dataset\boat.512.tiff"),
    ("Baboon", r"E:\Dataset\Baboon.tiff"),
]

CR = 0.90
X0 = 0.123456
R = 3.99
SEED = 1234

REPEATS = 3

OUT_DIR = Path("results_runtime")


# =========================
# Helper
# =========================

def run_one(image_name: str, image_path: str, run_id: int):
    """
    Run one encryption-decryption timing test.
    """
    plain = base.read_gray_512(image_path)

    # Encryption timing
    t1 = time.perf_counter()
    Hc, Phi, key = base.encrypt(
        plain,
        cr=CR,
        x0=X0,
        r=R,
        seed=SEED + run_id
    )
    t2 = time.perf_counter()

    # Decryption timing
    dec = base.decrypt(
        Hc,
        Phi,
        key,
        fista_lam=2e-3,
        fista_iters=400
    )
    t3 = time.perf_counter()

    enc_time = t2 - t1
    dec_time = t3 - t2
    total_time = t3 - t1

    psnr_value = float(base.psnr(plain, dec))
    ssim_value = float(base.ssim(plain, dec))

    return {
        "image": image_name,
        "run_id": run_id,
        "cr": CR,
        "enc_time_sec": enc_time,
        "dec_time_sec": dec_time,
        "total_time_sec": total_time,
        "psnr": psnr_value,
        "ssim": ssim_value,
    }


def summarize_rows(rows):
    """
    Compute mean/std for each image.
    """
    summary = []

    image_names = sorted(set(r["image"] for r in rows), key=lambda x: ["Baboon", "Boat", "Cameraman", "Peppers"].index(x) if x in ["Baboon", "Boat", "Cameraman", "Peppers"] else x)

    # 为了保持你想要的顺序，这里重排
    desired_order = ["Cameraman", "Peppers", "Boat", "Baboon"]
    image_names = [x for x in desired_order if x in set(r["image"] for r in rows)]

    for image_name in image_names:
        sub = [r for r in rows if r["image"] == image_name]

        enc_times = np.array([r["enc_time_sec"] for r in sub], dtype=np.float64)
        dec_times = np.array([r["dec_time_sec"] for r in sub], dtype=np.float64)
        total_times = np.array([r["total_time_sec"] for r in sub], dtype=np.float64)

        psnrs = np.array([r["psnr"] for r in sub], dtype=np.float64)
        ssims = np.array([r["ssim"] for r in sub], dtype=np.float64)

        summary.append({
            "image": image_name,
            "cr": CR,

            "enc_time_mean_sec": float(np.mean(enc_times)),
            "enc_time_std_sec": float(np.std(enc_times, ddof=0)),

            "dec_time_mean_sec": float(np.mean(dec_times)),
            "dec_time_std_sec": float(np.std(dec_times, ddof=0)),

            "total_time_mean_sec": float(np.mean(total_times)),
            "total_time_std_sec": float(np.std(total_times, ddof=0)),

            "psnr_mean": float(np.mean(psnrs)),
            "ssim_mean": float(np.mean(ssims)),
        })

    return summary


def save_csv(path: Path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_bar_chart(summary_rows):
    """
    Draw grouped bar chart:
        Encryption / Decryption / Total
    """
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    images = [r["image"] for r in summary_rows]
    enc_means = [r["enc_time_mean_sec"] for r in summary_rows]
    dec_means = [r["dec_time_mean_sec"] for r in summary_rows]
    total_means = [r["total_time_mean_sec"] for r in summary_rows]

    enc_stds = [r["enc_time_std_sec"] for r in summary_rows]
    dec_stds = [r["dec_time_std_sec"] for r in summary_rows]
    total_stds = [r["total_time_std_sec"] for r in summary_rows]

    x = np.arange(len(images))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=300)

    ax.bar(x - width, enc_means, width, yerr=enc_stds, capsize=4, label="Encryption")
    ax.bar(x,         dec_means, width, yerr=dec_stds, capsize=4, label="Decryption")
    ax.bar(x + width, total_means, width, yerr=total_stds, capsize=4, label="Total")

    ax.set_xticks(x)
    ax.set_xticklabels(images, fontsize=12)
    ax.set_ylabel("Time (s)", fontsize=13)
    ax.set_xlabel("Test image", fontsize=13)
    ax.set_title("Running time analysis", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    png_path = OUT_DIR / "runtime_bar_chart.png"
    tiff_path = OUT_DIR / "runtime_bar_chart.tiff"
    pdf_path = OUT_DIR / "runtime_bar_chart.pdf"

    plt.savefig(str(png_path), dpi=300, bbox_inches="tight")
    plt.savefig(str(tiff_path), dpi=300, bbox_inches="tight")
    plt.savefig(str(pdf_path), bbox_inches="tight")
    plt.close(fig)

    return png_path, tiff_path, pdf_path


# =========================
# Main
# =========================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    print("========== Running time analysis ==========")
    print(f"CR = {CR}, repeats = {REPEATS}")
    print()

    for image_name, image_path in IMAGE_LIST:
        print(f"Processing {image_name} ...")

        if not Path(image_path).exists():
            print(f"[SKIP] Not found: {image_path}")
            continue

        for run_id in range(1, REPEATS + 1):
            row = run_one(image_name, image_path, run_id)
            all_rows.append(row)

            print(
                f"  Run {run_id}: "
                f"Enc={row['enc_time_sec']:.4f}s, "
                f"Dec={row['dec_time_sec']:.4f}s, "
                f"Total={row['total_time_sec']:.4f}s, "
                f"PSNR={row['psnr']:.4f}, "
                f"SSIM={row['ssim']:.6f}"
            )

        print()

    # Save each run
    each_csv = OUT_DIR / "runtime_each_run.csv"
    save_csv(
        each_csv,
        all_rows,
        fieldnames=[
            "image",
            "run_id",
            "cr",
            "enc_time_sec",
            "dec_time_sec",
            "total_time_sec",
            "psnr",
            "ssim",
        ]
    )

    # Summary
    summary_rows = summarize_rows(all_rows)

    summary_csv = OUT_DIR / "runtime_summary.csv"
    save_csv(
        summary_csv,
        summary_rows,
        fieldnames=[
            "image",
            "cr",
            "enc_time_mean_sec",
            "enc_time_std_sec",
            "dec_time_mean_sec",
            "dec_time_std_sec",
            "total_time_mean_sec",
            "total_time_std_sec",
            "psnr_mean",
            "ssim_mean",
        ]
    )

    # Plot
    png_path, tiff_path, pdf_path = plot_bar_chart(summary_rows)

    print("========== Finished ==========")
    print("Saved:")
    print(" ", each_csv)
    print(" ", summary_csv)
    print(" ", png_path)
    print(" ", tiff_path)
    print(" ", pdf_path)

    print("\nSummary:")
    for row in summary_rows:
        print(
            f"{row['image']:10s} | "
            f"Enc={row['enc_time_mean_sec']:.4f}±{row['enc_time_std_sec']:.4f}s | "
            f"Dec={row['dec_time_mean_sec']:.4f}±{row['dec_time_std_sec']:.4f}s | "
            f"Total={row['total_time_mean_sec']:.4f}±{row['total_time_std_sec']:.4f}s"
        )


if __name__ == "__main__":
    main()