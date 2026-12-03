# -*- coding: utf-8 -*-
"""
Key sensitivity visualization for Peppers image.

This script generates a figure showing:
(a) Plain image
(b) Cipher phase image
(c) Correct-key decrypted image
(d) Decrypted image with wrong x0_hologram
(e) Decrypted image with wrong r

Run:
    python run_key_sensitivity_visualization.py

Output:
    results_key_sensitivity_visual/peppers_key_sensitivity_visual.png
    results_key_sensitivity_visual/peppers_key_sensitivity_visual.tiff
    results_key_sensitivity_visual/peppers_key_sensitivity_visual.pdf
    results_key_sensitivity_visual/peppers_key_sensitivity_metrics.csv
"""

import copy
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt

import fdcs_dh_ref512 as base


# =========================
# Settings
# =========================

IMAGE_NAME = "Peppers"
IMAGE_PATH = r"E:\Dataset\Peppers.tiff"

CR = 0.90
X0 = 0.123456
R = 3.99
SEED = 1234

EPS_X0_HOLOGRAM = 1e-14
EPS_R = 1e-12

OUT_DIR = Path("results_key_sensitivity_visual")


# =========================
# Helper functions
# =========================

def phase_cipher_image01(Hc: np.ndarray) -> np.ndarray:
    """
    Complex hologram ciphertext -> phase image in [0,1].
    """
    phase = np.angle(Hc)
    phase01 = (phase + np.pi) / (2.0 * np.pi)
    return np.clip(phase01, 0, 1)


def write_gray01(path: Path, img01: np.ndarray):
    """
    Save grayscale image in [0,1].
    """
    img_u8 = np.clip(img01 * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), img_u8)


def make_wrong_x0_hologram_key(key: dict, eps: float) -> dict:
    """
    Perturb the dynamic holographic phase initial value x0_hologram.
    """
    wrong_key = copy.deepcopy(key)

    if "dynamic_hologram" in wrong_key and "x0_hologram" in wrong_key["dynamic_hologram"]:
        x = float(wrong_key["dynamic_hologram"]["x0_hologram"])
        wrong_key["dynamic_hologram"]["x0_hologram"] = float((x + eps) % 1.0)
    else:
        x = float(wrong_key["logistic"]["x0"])
        wrong_key["logistic"]["x0"] = float((x + eps) % 1.0)

    return wrong_key


def make_wrong_r_key(key: dict, eps: float) -> dict:
    """
    Perturb the logistic control parameter r.
    """
    wrong_key = copy.deepcopy(key)
    wrong_key["logistic"]["r"] = float(wrong_key["logistic"]["r"] + eps)
    return wrong_key


def try_decrypt(Hc, Phi, key, plain, name):
    """
    Try to decrypt and compute PSNR/SSIM.
    """
    try:
        dec = base.decrypt(
            Hc,
            Phi,
            key,
            fista_lam=2e-3,
            fista_iters=400
        )

        psnr_value = float(base.psnr(plain, dec))
        ssim_value = float(base.ssim(plain, dec))

        return {
            "name": name,
            "success": True,
            "image": np.clip(dec, 0, 1),
            "psnr": psnr_value,
            "ssim": ssim_value,
            "error": "",
        }

    except Exception as e:
        return {
            "name": name,
            "success": False,
            "image": None,
            "psnr": None,
            "ssim": None,
            "error": str(e),
        }


def draw_failed_panel(ax, text="Decryption\nfailed"):
    """
    Draw a placeholder panel when decryption fails.
    """
    blank = np.ones((512, 512), dtype=np.float64) * 0.92
    ax.imshow(blank, cmap="gray", vmin=0, vmax=1)
    ax.text(
        256,
        256,
        text,
        ha="center",
        va="center",
        fontsize=16,
        color="black"
    )


def add_panel_label(ax, label):
    """
    Put panel label below each subplot.
    """
    ax.text(
        0.5,
        -0.08,
        label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=15
    )


# =========================
# Main
# =========================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Read plain image
    plain = base.read_gray_512(IMAGE_PATH)

    # 2. Encrypt
    Hc, Phi, key = base.encrypt(
        plain,
        cr=CR,
        x0=X0,
        r=R,
        seed=SEED
    )

    cipher_phase = phase_cipher_image01(Hc)

    # 3. Save ciphertext and keys
    np.save(str(OUT_DIR / "peppers_cipher_hologram.npy"), Hc)
    np.save(str(OUT_DIR / "peppers_Phi.npy"), Phi)

    with open(OUT_DIR / "peppers_correct_keystruct.json", "w", encoding="utf-8") as f:
        json.dump(key, f, ensure_ascii=False, indent=2)

    write_gray01(OUT_DIR / "peppers_plain.png", plain)
    write_gray01(OUT_DIR / "peppers_cipher_phase.png", cipher_phase)

    # 4. Correct decryption
    correct_result = try_decrypt(Hc, Phi, key, plain, "Correct key")

    # 5. Wrong x0_hologram decryption
    wrong_x0_key = make_wrong_x0_hologram_key(key, EPS_X0_HOLOGRAM)

    with open(OUT_DIR / "peppers_wrong_x0_hologram_keystruct.json", "w", encoding="utf-8") as f:
        json.dump(wrong_x0_key, f, ensure_ascii=False, indent=2)

    wrong_x0_result = try_decrypt(
        Hc,
        Phi,
        wrong_x0_key,
        plain,
        f"Wrong x0_hologram + {EPS_X0_HOLOGRAM:.0e}"
    )

    # 6. Wrong r decryption
    wrong_r_key = make_wrong_r_key(key, EPS_R)

    with open(OUT_DIR / "peppers_wrong_r_keystruct.json", "w", encoding="utf-8") as f:
        json.dump(wrong_r_key, f, ensure_ascii=False, indent=2)

    wrong_r_result = try_decrypt(
        Hc,
        Phi,
        wrong_r_key,
        plain,
        f"Wrong r + {EPS_R:.0e}"
    )

    # 7. Save decrypted images
    if correct_result["success"]:
        write_gray01(OUT_DIR / "peppers_correct_decrypted.png", correct_result["image"])

    if wrong_x0_result["success"]:
        write_gray01(OUT_DIR / "peppers_wrong_x0_hologram_decrypted.png", wrong_x0_result["image"])

    if wrong_r_result["success"]:
        write_gray01(OUT_DIR / "peppers_wrong_r_decrypted.png", wrong_r_result["image"])

    # 8. Save metrics
    csv_path = OUT_DIR / "peppers_key_sensitivity_metrics.csv"

    rows = [
        {
            "case": "correct_key",
            "success": correct_result["success"],
            "psnr": correct_result["psnr"],
            "ssim": correct_result["ssim"],
            "error": correct_result["error"],
        },
        {
            "case": "wrong_x0_hologram",
            "success": wrong_x0_result["success"],
            "psnr": wrong_x0_result["psnr"],
            "ssim": wrong_x0_result["ssim"],
            "error": wrong_x0_result["error"],
        },
        {
            "case": "wrong_r",
            "success": wrong_r_result["success"],
            "psnr": wrong_r_result["psnr"],
            "ssim": wrong_r_result["ssim"],
            "error": wrong_r_result["error"],
        },
    ]

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["case", "success", "psnr", "ssim", "error"]
        )
        writer.writeheader()
        writer.writerows(rows)

    # 9. Plot visualization figure
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 5, figsize=(17, 4.2), dpi=300)

    # (a) Plain image
    axes[0].imshow(plain, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Plain image", fontsize=13)
    add_panel_label(axes[0], "(a)")

    # (b) Cipher image
    axes[1].imshow(cipher_phase, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Cipher image", fontsize=13)
    add_panel_label(axes[1], "(b)")

    # (c) Correct key
    if correct_result["success"]:
        axes[2].imshow(correct_result["image"], cmap="gray", vmin=0, vmax=1)
        axes[2].set_title(
            f"Correct key\nPSNR={correct_result['psnr']:.2f}, SSIM={correct_result['ssim']:.4f}",
            fontsize=11
        )
    else:
        draw_failed_panel(axes[2])
        axes[2].set_title("Correct key", fontsize=13)
    add_panel_label(axes[2], "(c)")

    # (d) Wrong x0_hologram
    if wrong_x0_result["success"]:
        axes[3].imshow(wrong_x0_result["image"], cmap="gray", vmin=0, vmax=1)
        axes[3].set_title(
            f"Wrong $x_{{0,h}}+10^{{-14}}$\nPSNR={wrong_x0_result['psnr']:.2f}, SSIM={wrong_x0_result['ssim']:.4f}",
            fontsize=11
        )
    else:
        draw_failed_panel(axes[3])
        axes[3].set_title("Wrong $x_{0,h}+10^{-14}$", fontsize=11)
    add_panel_label(axes[3], "(d)")

    # (e) Wrong r
    if wrong_r_result["success"]:
        axes[4].imshow(wrong_r_result["image"], cmap="gray", vmin=0, vmax=1)
        axes[4].set_title(
            f"Wrong $r+10^{{-12}}$\nPSNR={wrong_r_result['psnr']:.2f}, SSIM={wrong_r_result['ssim']:.4f}",
            fontsize=11
        )
    else:
        draw_failed_panel(axes[4], text="Decryption\nfailed")
        axes[4].set_title("Wrong $r+10^{-12}$", fontsize=11)
    add_panel_label(axes[4], "(e)")

    for ax in axes:
        ax.axis("off")

    plt.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.82,
        bottom=0.15,
        wspace=0.08
    )

    png_path = OUT_DIR / "peppers_key_sensitivity_visual.png"
    tiff_path = OUT_DIR / "peppers_key_sensitivity_visual.tiff"
    pdf_path = OUT_DIR / "peppers_key_sensitivity_visual.pdf"

    plt.savefig(str(png_path), dpi=300, bbox_inches="tight")
    plt.savefig(str(tiff_path), dpi=300, bbox_inches="tight")
    plt.savefig(str(pdf_path), bbox_inches="tight")

    plt.close(fig)

    print("Finished.")
    print("Saved:")
    print(" ", png_path)
    print(" ", tiff_path)
    print(" ", pdf_path)
    print(" ", csv_path)

    print("\nMetrics:")
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()