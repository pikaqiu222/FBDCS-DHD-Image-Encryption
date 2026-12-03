# -*- coding: utf-8 -*-
"""
3D histogram analysis for plaintext and ciphertext images.

Images:
    Cameraman, Peppers, Boat, Baboon

Output:
    results_histogram_3d/histogram_3d_plain_cipher.png
    results_histogram_3d/histogram_3d_plain_cipher.tiff
    results_histogram_3d/histogram_3d_plain_cipher.pdf

Run:
    python run_histogram_3d_analysis.py
"""

from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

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

OUT_DIR = Path("results_histogram_3d")

# 颜色顺序对应 Cameraman, Peppers, Boat, Baboon
COLORS = [
    "#1f3aff",  # blue
    "#ff1f1f",  # red
    "#00ff2a",  # green
    "#222222",  # black
]


# =========================
# Helper functions
# =========================

def read_gray_512_u8(path: str) -> np.ndarray:
    """
    读取图像并转为 512×512 灰度 uint8。
    即使输入是彩色图，也会转灰度用于灰度直方图分析。
    """
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise FileNotFoundError(path)

    img = cv2.resize(img, (512, 512), interpolation=cv2.INTER_AREA)

    return img.astype(np.uint8)


def phase_cipher_uint8(Hc: np.ndarray) -> np.ndarray:
    """
    将复数全息密文转换为相位密文图，用于直方图和安全性展示。
    """
    phase = np.angle(Hc)
    phase01 = (phase + np.pi) / (2.0 * np.pi)
    phase_u8 = np.clip(phase01 * 255.0, 0, 255).astype(np.uint8)

    return phase_u8


def calc_hist_u8(img_u8: np.ndarray) -> np.ndarray:
    """
    计算 0~255 灰度直方图。
    """
    hist = np.bincount(img_u8.reshape(-1), minlength=256).astype(np.float64)
    return hist


def smooth_hist(hist: np.ndarray, window: int = 3) -> np.ndarray:
    """
    轻微平滑直方图，方便画 3D 曲面。
    如果想完全显示原始直方图，可以把 window 改成 1。
    """
    if window <= 1:
        return hist

    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(hist, kernel, mode="same")


def collect_plain_and_cipher_hists():
    """
    对四张图分别生成：
    1. 明文直方图
    2. 密文相位图直方图
    """
    plain_hists = []
    cipher_hists = []

    cipher_dir = OUT_DIR / "cipher_phase_images"
    cipher_dir.mkdir(parents=True, exist_ok=True)

    for idx, (name, path) in enumerate(IMAGE_LIST):
        print(f"Processing {name} ...")

        plain_u8 = read_gray_512_u8(path)
        plain01 = plain_u8.astype(np.float64) / 255.0

        # 调用你当前最终版加密算法
        Hc, Phi, key = base.encrypt(
            plain01,
            cr=CR,
            x0=X0,
            r=R,
            seed=SEED + idx
        )

        cipher_phase_u8 = phase_cipher_uint8(Hc)

        # 保存密文相位图，方便论文展示
        cv2.imwrite(str(cipher_dir / f"{name}_cipher_phase.png"), cipher_phase_u8)

        plain_hist = calc_hist_u8(plain_u8)
        cipher_hist = calc_hist_u8(cipher_phase_u8)

        # 轻微平滑，让 3D 图更接近你发的论文图风格
        plain_hist = smooth_hist(plain_hist, window=3)
        cipher_hist = smooth_hist(cipher_hist, window=3)

        plain_hists.append(plain_hist)
        cipher_hists.append(cipher_hist)

    return np.array(plain_hists), np.array(cipher_hists)


def plot_3d_hist(ax, hists, title, zlim=None):
    """
    绘制 3D 叠加直方图。
    x: gray value
    y: image index
    z: pixel count
    """
    x = np.arange(256)

    verts = []
    facecolors = []

    for i, hist in enumerate(hists):
        # 多边形需要从 z=0 起始，再回到 z=0
        xs = np.concatenate(([0], x, [255]))
        zs = np.concatenate(([0], hist, [0]))

        verts.append(list(zip(xs, zs)))
        facecolors.append(COLORS[i])

    poly = PolyCollection(
        verts,
        facecolors=facecolors,
        edgecolors=facecolors,
        linewidths=0.35,
        alpha=0.75
    )

    y_positions = np.arange(len(IMAGE_LIST))

    ax.add_collection3d(poly, zs=y_positions, zdir="y")

    ax.set_xlim(0, 255)
    ax.set_ylim(-0.3, len(IMAGE_LIST) - 0.3)

    if zlim is None:
        zmax = np.max(hists) * 1.15
        ax.set_zlim(0, zmax)
    else:
        ax.set_zlim(0, zlim)

    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_yticks(y_positions)
    ax.set_yticklabels([name for name, _ in IMAGE_LIST])

    # z 轴刻度自动生成
    ax.tick_params(axis="both", labelsize=12)
    ax.tick_params(axis="z", labelsize=12)

    ax.set_xlabel("Gray value", labelpad=10)
    ax.set_zlabel("Frequency", labelpad=8)

    # ax.set_title(title, pad=18, fontsize=16)

    # 视角设置，接近你给的参考图
    ax.view_init(elev=26, azim=-58)

    # 网格和背景样式
    ax.grid(True)

    ax.xaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))

    ax.xaxis.pane.set_edgecolor("0.6")
    ax.yaxis.pane.set_edgecolor("0.6")
    ax.zaxis.pane.set_edgecolor("0.6")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plain_hists, cipher_hists = collect_plain_and_cipher_hists()

    # 你发的参考图里左图 z 轴大一些，右图 z 轴小一些。
    # 这里使用动态上限，也可以手动固定：
    # plain_zlim = 7500
    # cipher_zlim = 1800
    plain_zlim = max(7500, float(np.max(plain_hists) * 1.15))
    cipher_zlim = max(1800, float(np.max(cipher_hists) * 1.15))

    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(16, 7), dpi=300)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    plot_3d_hist(
        ax1,
        plain_hists,
        title="(a) Plaintext image",
        zlim=plain_zlim
    )

    plot_3d_hist(
        ax2,
        cipher_hists,
        title="(b) Ciphertext image",
        zlim=cipher_zlim
    )

    plt.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.90,
        bottom=0.12,
        wspace=0.03
    )

    fig.text(0.285, 0.035, "(a) Plaintext image", ha="center", va="center", fontsize=18)
    fig.text(0.735, 0.035, "(b) Ciphertext image", ha="center", va="center", fontsize=18)
    png_path = OUT_DIR / "histogram_3d_plain_cipher.png"
    tiff_path = OUT_DIR / "histogram_3d_plain_cipher.tiff"
    pdf_path = OUT_DIR / "histogram_3d_plain_cipher.pdf"

    plt.savefig(str(png_path), dpi=300, bbox_inches="tight")
    plt.savefig(str(tiff_path), dpi=300, bbox_inches="tight")
    plt.savefig(str(pdf_path), bbox_inches="tight")

    plt.close(fig)

    print("Finished.")
    print("Saved:")
    print(" ", png_path)
    print(" ", tiff_path)
    print(" ", pdf_path)


if __name__ == "__main__":
    main()