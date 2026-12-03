# -*- coding: utf-8 -*-
"""
Color-image extension experiment for fdcs_dh_ref512.py.

Two COCO color images are encrypted and decrypted by separately processing
their R, G, and B channels.

The script generates:
1. Original color images
2. 3D RGB histograms of plaintext images
3. RGB cipher phase images
4. 3D RGB histograms of ciphertext images
5. Decrypted color images
6. PSNR, SSIM and security metrics
7. A 2×5 composite figure for paper presentation

Run:
    python run_color_experiment.py

Outputs:
    results_color_coco/
        color_experiment_results.csv
        color_image_experiment_panel.png
        color_image_experiment_panel.tiff
        color_image_experiment_panel.pdf
"""

import csv
import json
import time
from pathlib import Path
from PIL import Image

import cv2
import matplotlib

# 避免无图形界面环境报错
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.ticker import MaxNLocator
from skimage.metrics import structural_similarity as skimage_ssim

import fdcs_dh_ref512 as base


# =========================================================
# 1. Experiment settings
# =========================================================

IMAGE_LIST = [
    (
        "COCO_2164",
        r"E:\Dataset\COCO train2017\train2017\000000002164.jpg",
    ),
    (
        "COCO_0081",
        r"E:\Dataset\COCO train2017\train2017\000000000081.jpg",
    ),
]

CR = 0.90

X0 = 0.123456
R = 3.99
SEED = 1234

FISTA_LAM = 2e-3
FISTA_ITERS = 400

OUT_ROOT = Path(
    r"E:\Pythonxm\xuanzejiami\results_color_coco"
)

# 三通道采用不同的初始值偏移，提高通道之间的独立性
CHANNEL_OFFSETS = {
    "R": 0.000000,
    "G": 0.111111,
    "B": 0.222222,
}

CHANNEL_NAMES = ["R", "G", "B"]


# =========================================================
# 2. Image input and output
# =========================================================

def read_color_512_rgb(path: str) -> np.ndarray:
    """
    Read a color image and convert it to:
        RGB format
        512×512
        float64
        range [0,1]
    """
    image_path = Path(path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image file not found: {path}"
        )

    img_bgr = cv2.imread(
        str(image_path),
        cv2.IMREAD_COLOR,
    )

    if img_bgr is None:
        raise RuntimeError(
            f"Failed to read image: {path}"
        )

    img_bgr = cv2.resize(
        img_bgr,
        (512, 512),
        interpolation=cv2.INTER_AREA,
    )

    img_rgb = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB,
    )

    return img_rgb.astype(np.float64) / 255.0


def rgb01_to_uint8(img_rgb01: np.ndarray) -> np.ndarray:
    """
    Convert RGB image from [0,1] to uint8 [0,255].
    """
    return np.clip(
        img_rgb01 * 255.0,
        0,
        255,
    ).astype(np.uint8)


def write_color_rgb(
    path: Path,
    img_rgb01: np.ndarray,
) -> None:
    """
    Save an RGB image whose value range is [0,1].
    """
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    img_rgb_u8 = rgb01_to_uint8(
        img_rgb01
    )

    img_bgr_u8 = cv2.cvtColor(
        img_rgb_u8,
        cv2.COLOR_RGB2BGR,
    )

    success = cv2.imwrite(
        str(path),
        img_bgr_u8,
    )

    if not success:
        raise RuntimeError(
            f"Failed to save image: {path}"
        )


def write_color_rgb_u8(
    path: Path,
    img_rgb_u8: np.ndarray,
) -> None:
    """
    Save an RGB uint8 image.
    """
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    img_bgr_u8 = cv2.cvtColor(
        img_rgb_u8,
        cv2.COLOR_RGB2BGR,
    )

    success = cv2.imwrite(
        str(path),
        img_bgr_u8,
    )

    if not success:
        raise RuntimeError(
            f"Failed to save image: {path}"
        )


def phase_cipher_uint8(
    hologram: np.ndarray,
) -> np.ndarray:
    """
    Convert a complex hologram into a phase cipher image.

    Output:
        uint8 image in [0,255]
    """
    phase = np.angle(hologram)

    phase01 = (
        phase + np.pi
    ) / (
        2.0 * np.pi
    )

    return np.clip(
        phase01 * 255.0,
        0,
        255,
    ).astype(np.uint8)


# =========================================================
# 3. Quality and security metrics
# =========================================================

def color_psnr(
    image_a: np.ndarray,
    image_b: np.ndarray,
) -> float:
    """
    Calculate color-image PSNR.
    """
    image_a = np.clip(
        image_a,
        0,
        1,
    )

    image_b = np.clip(
        image_b,
        0,
        1,
    )

    mse = np.mean(
        (image_a - image_b) ** 2
    )

    if mse < 1e-12:
        return 99.0

    return float(
        10.0 * np.log10(
            1.0 / mse
        )
    )


def color_ssim(
    image_a: np.ndarray,
    image_b: np.ndarray,
) -> float:
    """
    Calculate RGB color-image SSIM.
    """
    image_a = np.clip(
        image_a,
        0,
        1,
    ).astype(np.float64)

    image_b = np.clip(
        image_b,
        0,
        1,
    ).astype(np.float64)

    return float(
        skimage_ssim(
            image_a,
            image_b,
            data_range=1.0,
            channel_axis=2,
        )
    )


def information_entropy_u8(
    img_u8: np.ndarray,
) -> float:
    """
    Calculate the entropy of each RGB channel and return the average.
    """
    if img_u8.ndim == 2:
        channels = [img_u8]
    else:
        channels = [
            img_u8[:, :, channel_index]
            for channel_index in range(
                img_u8.shape[2]
            )
        ]

    entropy_values = []

    for channel in channels:
        histogram = np.bincount(
            channel.reshape(-1),
            minlength=256,
        ).astype(np.float64)

        probability = (
            histogram
            / np.sum(histogram)
        )

        probability = probability[
            probability > 0
        ]

        entropy = -np.sum(
            probability
            * np.log2(probability)
        )

        entropy_values.append(
            entropy
        )

    return float(
        np.mean(entropy_values)
    )


def adjacent_corr_u8(
    img_u8: np.ndarray,
    direction: str,
) -> float:
    """
    Calculate adjacent-pixel correlation for each RGB channel
    and return the average.
    """
    if img_u8.ndim == 2:
        channels = [img_u8]
    else:
        channels = [
            img_u8[:, :, channel_index]
            for channel_index in range(
                img_u8.shape[2]
            )
        ]

    correlation_values = []

    for channel in channels:
        image = channel.astype(
            np.float64
        )

        if direction == "horizontal":
            x = image[:, :-1].reshape(-1)
            y = image[:, 1:].reshape(-1)

        elif direction == "vertical":
            x = image[:-1, :].reshape(-1)
            y = image[1:, :].reshape(-1)

        elif direction == "diagonal":
            x = image[:-1, :-1].reshape(-1)
            y = image[1:, 1:].reshape(-1)

        else:
            raise ValueError(
                f"Unknown direction: {direction}"
            )

        if (
            np.std(x) < 1e-12
            or np.std(y) < 1e-12
        ):
            correlation_values.append(
                0.0
            )
        else:
            correlation_values.append(
                np.corrcoef(x, y)[0, 1]
            )

    return float(
        np.mean(correlation_values)
    )


def npcr_uaci_color(
    cipher_a_u8: np.ndarray,
    cipher_b_u8: np.ndarray,
):
    """
    Calculate color-image NPCR and UACI using all RGB components.
    """
    cipher_a = cipher_a_u8.astype(
        np.int16
    )

    cipher_b = cipher_b_u8.astype(
        np.int16
    )

    difference = (
        cipher_a != cipher_b
    )

    npcr = (
        np.sum(difference)
        / difference.size
        * 100.0
    )

    uaci = (
        np.mean(
            np.abs(
                cipher_a - cipher_b
            ) / 255.0
        )
        * 100.0
    )

    return float(npcr), float(uaci)


def modify_one_rgb_pixel(
    img_rgb01: np.ndarray,
) -> np.ndarray:
    """
    Change the central pixel by one gray level in all RGB channels.
    """
    img_u8 = rgb01_to_uint8(
        img_rgb01
    )

    modified = img_u8.copy()

    height, width, _ = modified.shape

    row = height // 2
    column = width // 2

    for channel_index in range(3):
        modified[
            row,
            column,
            channel_index,
        ] = np.uint8(
            (
                int(
                    modified[
                        row,
                        column,
                        channel_index,
                    ]
                )
                + 1
            )
            % 256
        )

    return (
        modified.astype(np.float64)
        / 255.0
    )


# =========================================================
# 4. RGB channel encryption and decryption
# =========================================================

def encrypt_color(
    img_rgb01: np.ndarray,
    cr: float,
    root_dir: Path,
    prefix: str,
):
    """
    Encrypt the R, G, and B channels separately.
    """
    hologram_dict = {}
    phi_dict = {}
    key_dict = {}

    phase_channels = []

    encrypted_dir = (
        root_dir / "encrypted"
    )

    key_dir = (
        root_dir / "keys"
    )

    encrypted_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    key_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for channel_index, channel_name in enumerate(
        CHANNEL_NAMES
    ):
        channel = img_rgb01[
            :,
            :,
            channel_index,
        ]

        channel_x0 = (
            X0
            + CHANNEL_OFFSETS[channel_name]
        ) % 1.0

        if channel_x0 < 1e-6:
            channel_x0 += 1e-6

        hologram, phi, key = base.encrypt(
            channel,
            cr=cr,
            x0=channel_x0,
            r=R,
            seed=SEED + channel_index,
        )

        key["color_channel"] = (
            channel_name
        )

        key["x0_channel"] = float(
            channel_x0
        )

        hologram_dict[
            channel_name
        ] = hologram

        phi_dict[
            channel_name
        ] = phi

        key_dict[
            channel_name
        ] = key

        np.save(
            str(
                encrypted_dir
                / (
                    f"{prefix}_{channel_name}"
                    "_cipher_hologram.npy"
                )
            ),
            hologram,
        )

        np.save(
            str(
                key_dir
                / (
                    f"{prefix}_{channel_name}"
                    "_Phi.npy"
                )
            ),
            phi,
        )

        key_path = (
            key_dir
            / (
                f"{prefix}_{channel_name}"
                "_keystruct.json"
            )
        )

        with open(
            key_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                key,
                file,
                ensure_ascii=False,
                indent=2,
            )

        phase_u8 = phase_cipher_uint8(
            hologram
        )

        phase_channels.append(
            phase_u8
        )

        cv2.imwrite(
            str(
                encrypted_dir
                / (
                    f"{prefix}_{channel_name}"
                    "_cipher_phase.png"
                )
            ),
            phase_u8,
        )

    # 按 R、G、B 顺序组成彩色相位密文图
    phase_rgb_u8 = np.stack(
        phase_channels,
        axis=2,
    ).astype(np.uint8)

    write_color_rgb_u8(
        encrypted_dir
        / f"{prefix}_cipher_phase_rgb.png",
        phase_rgb_u8,
    )

    return (
        hologram_dict,
        phi_dict,
        key_dict,
        phase_rgb_u8,
    )


def decrypt_color(
    hologram_dict,
    phi_dict,
    key_dict,
) -> np.ndarray:
    """
    Decrypt the R, G, and B channels separately and merge them.
    """
    decrypted_channels = []

    for channel_name in CHANNEL_NAMES:
        decrypted_channel = base.decrypt(
            hologram_dict[channel_name],
            phi_dict[channel_name],
            key_dict[channel_name],
            fista_lam=FISTA_LAM,
            fista_iters=FISTA_ITERS,
        )

        decrypted_channels.append(
            decrypted_channel
        )

    decrypted_rgb = np.stack(
        decrypted_channels,
        axis=2,
    )

    return np.clip(
        decrypted_rgb,
        0,
        1,
    )


# =========================================================
# 5. 3D RGB histogram
# =========================================================

def calculate_rgb_histograms(
    image_rgb_u8: np.ndarray,
):
    """
    Calculate 256-bin histograms for R, G and B channels.
    """
    histograms = []

    for channel_index in range(3):
        histogram = np.bincount(
            image_rgb_u8[
                :,
                :,
                channel_index,
            ].reshape(-1),
            minlength=256,
        ).astype(np.float64)

        histograms.append(
            histogram
        )

    return histograms


def round_histogram_limit(
    maximum_value: float,
    step: int,
) -> float:
    """
    Round the histogram upper limit to a convenient value.
    """
    if maximum_value <= 0:
        return float(step)

    return float(
        np.ceil(
            maximum_value / step
        ) * step
    )


def plot_rgb_histogram_3d(
    axis,
    image_rgb_u8: np.ndarray,
    cipher_histogram: bool = False,
) -> None:
    """
    Plot an RGB 3D histogram similar to the reference figure.

    X axis: gray value
    Y axis: R, G, B channels
    Z axis: frequency
    """
    histogram_list = (
        calculate_rgb_histograms(
            image_rgb_u8
        )
    )

    x_values = np.arange(
        256,
        dtype=np.float64,
    )

    vertices = []

    for histogram in histogram_list:
        channel_vertices = [
            (0.0, 0.0)
        ]

        channel_vertices.extend(
            list(
                zip(
                    x_values,
                    histogram,
                )
            )
        )

        channel_vertices.append(
            (255.0, 0.0)
        )

        vertices.append(
            channel_vertices
        )

    face_colors = [
        (1.0, 0.0, 0.0, 0.72),
        (0.0, 1.0, 0.0, 0.72),
        (0.0, 0.0, 1.0, 0.72),
    ]

    edge_colors = [
        (0.85, 0.0, 0.0, 0.90),
        (0.0, 0.75, 0.0, 0.90),
        (0.0, 0.0, 0.85, 0.90),
    ]

    polygon_collection = PolyCollection(
        vertices,
        facecolors=face_colors,
        edgecolors=edge_colors,
        linewidths=0.35,
    )

    axis.add_collection3d(
        polygon_collection,
        zs=[0, 1, 2],
        zdir="y",
    )

    maximum_frequency = max(
        float(
            np.max(histogram)
        )
        for histogram in histogram_list
    )

    if cipher_histogram:
        z_limit = max(
            1800.0,
            round_histogram_limit(
                maximum_frequency * 1.08,
                200,
            ),
        )
    else:
        z_limit = round_histogram_limit(
            maximum_frequency * 1.08,
            500,
        )

    axis.set_xlim(
        0,
        255,
    )

    axis.set_ylim(
        -0.15,
        2.15,
    )

    axis.set_zlim(
        0,
        z_limit,
    )

    axis.set_xticks(
        [0, 50, 100, 150, 200, 250]
    )

    axis.set_yticks(
        [0, 1, 2]
    )

    axis.set_yticklabels(
        ["R", "G", "B"],
        fontsize=7,
    )

    axis.zaxis.set_major_locator(
        MaxNLocator(
            nbins=5,
            integer=True,
        )
    )

    axis.set_xlabel(
        "Gray value",
        fontsize=7,
        labelpad=1,
    )

    axis.tick_params(
        axis="x",
        labelsize=6,
        pad=0,
    )

    axis.tick_params(
        axis="y",
        labelsize=7,
        pad=0,
    )

    axis.tick_params(
        axis="z",
        labelsize=6,
        pad=0,
    )

    # 调整视角，使 R 通道位于前侧，接近参考图
    axis.view_init(
        elev=25,
        azim=-57,
    )

    axis.set_box_aspect(
        (1.45, 0.75, 1.0)
    )

    axis.grid(
        True,
        alpha=0.28,
    )

    # 透明背景面板
    axis.xaxis.pane.set_facecolor(
        (1.0, 1.0, 1.0, 0.0)
    )

    axis.yaxis.pane.set_facecolor(
        (1.0, 1.0, 1.0, 0.0)
    )

    axis.zaxis.pane.set_facecolor(
        (1.0, 1.0, 1.0, 0.0)
    )

    axis.xaxis.pane.set_edgecolor(
        (0.65, 0.65, 0.65, 0.55)
    )

    axis.yaxis.pane.set_edgecolor(
        (0.65, 0.65, 0.65, 0.55)
    )

    axis.zaxis.pane.set_edgecolor(
        (0.65, 0.65, 0.65, 0.55)
    )


# =========================================================
# 6. Run one image
# =========================================================

def run_one(
    image_name: str,
    image_path: str,
):
    """
    Run color-image encryption, decryption and security evaluation.
    """
    prefix = (
        f"{image_name}_cr090_color"
    )

    root_dir = (
        OUT_ROOT / prefix
    )

    plaintext_dir = (
        root_dir / "plaintext"
    )

    decrypted_dir = (
        root_dir / "decrypted"
    )

    plaintext_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    decrypted_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    image_rgb = read_color_512_rgb(
        image_path
    )

    write_color_rgb(
        plaintext_dir
        / f"{prefix}_plain.png",
        image_rgb,
    )

    start_time = time.perf_counter()

    # 正常加密
    (
        hologram_dict,
        phi_dict,
        key_dict,
        cipher_phase_rgb_u8,
    ) = encrypt_color(
        image_rgb,
        cr=CR,
        root_dir=root_dir,
        prefix=prefix,
    )

    # 正常解密
    decrypted_rgb = decrypt_color(
        hologram_dict,
        phi_dict,
        key_dict,
    )

    write_color_rgb(
        decrypted_dir
        / f"{prefix}_decrypted.png",
        decrypted_rgb,
    )

    psnr_value = color_psnr(
        image_rgb,
        decrypted_rgb,
    )

    ssim_value = color_ssim(
        image_rgb,
        decrypted_rgb,
    )

    # 单像素修改后的差分攻击实验
    modified_rgb = modify_one_rgb_pixel(
        image_rgb
    )

    (
        _,
        _,
        _,
        changed_cipher_phase_rgb_u8,
    ) = encrypt_color(
        modified_rgb,
        cr=CR,
        root_dir=(
            root_dir
            / "one_pixel_changed"
        ),
        prefix=(
            prefix
            + "_changed"
        ),
    )

    entropy_value = information_entropy_u8(
        cipher_phase_rgb_u8
    )

    corr_h = adjacent_corr_u8(
        cipher_phase_rgb_u8,
        "horizontal",
    )

    corr_v = adjacent_corr_u8(
        cipher_phase_rgb_u8,
        "vertical",
    )

    corr_d = adjacent_corr_u8(
        cipher_phase_rgb_u8,
        "diagonal",
    )

    npcr_value, uaci_value = (
        npcr_uaci_color(
            cipher_phase_rgb_u8,
            changed_cipher_phase_rgb_u8,
        )
    )

    elapsed_time = (
        time.perf_counter()
        - start_time
    )

    print(
        f"{image_name:12s} | "
        f"PSNR={psnr_value:.4f} dB | "
        f"SSIM={ssim_value:.6f} | "
        f"Entropy={entropy_value:.4f} | "
        f"Corr=({corr_h:.4f}, "
        f"{corr_v:.4f}, "
        f"{corr_d:.4f}) | "
        f"NPCR={npcr_value:.4f}% | "
        f"UACI={uaci_value:.4f}% | "
        f"Time={elapsed_time:.2f}s"
    )

    result_row = {
        "image": image_name,
        "image_path": image_path,
        "cr": CR,
        "psnr": psnr_value,
        "ssim": ssim_value,
        "entropy": entropy_value,
        "corr_h": corr_h,
        "corr_v": corr_v,
        "corr_d": corr_d,
        "npcr": npcr_value,
        "uaci": uaci_value,
        "output_dir": str(root_dir),
        "time_sec": elapsed_time,
    }

    visualization_data = {
        "image_name": image_name,
        "plain_rgb01": image_rgb,
        "plain_rgb_u8": rgb01_to_uint8(
            image_rgb
        ),
        "cipher_rgb_u8": (
            cipher_phase_rgb_u8
        ),
        "decrypted_rgb01": decrypted_rgb,
    }

    return result_row, visualization_data


# =========================================================
# 7. Composite paper figure
# =========================================================

def create_color_experiment_panel(
    visualization_rows: list,
) -> None:
    """
    Create a 2×5 figure:

        (a) Plain images
        (b) 3D plaintext RGB histograms
        (c) RGB cipher phase images
        (d) 3D ciphertext RGB histograms
        (e) Decrypted images
    """
    if len(visualization_rows) != 2:
        raise ValueError(
            "The composite figure requires exactly two images."
        )

    plt.rcParams["font.family"] = (
        "Times New Roman"
    )

    plt.rcParams["mathtext.fontset"] = (
        "stix"
    )

    plt.rcParams["axes.unicode_minus"] = (
        False
    )

    figure = plt.figure(
        figsize=(16.5, 8.5),
        dpi=300,
    )

    grid_spec = figure.add_gridspec(
        nrows=2,
        ncols=5,
        width_ratios=[
            1.00,
            1.43,
            1.00,
            1.43,
            1.00,
        ],
        height_ratios=[
            1.0,
            1.0,
        ],
        left=0.025,
        right=0.985,
        top=0.975,
        bottom=0.105,
        wspace=0.12,
        hspace=0.22,
    )

    bottom_axes = []

    for row_index, data in enumerate(
        visualization_rows
    ):
        # -------------------------------------------------
        # (a) Original image
        # -------------------------------------------------

        plain_axis = figure.add_subplot(
            grid_spec[
                row_index,
                0,
            ]
        )

        plain_axis.imshow(
            data["plain_rgb01"]
        )

        plain_axis.axis("off")

        # -------------------------------------------------
        # (b) Plaintext RGB histogram
        # -------------------------------------------------

        plain_hist_axis = figure.add_subplot(
            grid_spec[
                row_index,
                1,
            ],
            projection="3d",
        )

        plot_rgb_histogram_3d(
            plain_hist_axis,
            data["plain_rgb_u8"],
            cipher_histogram=False,
        )

        # -------------------------------------------------
        # (c) Cipher phase image
        # -------------------------------------------------

        cipher_axis = figure.add_subplot(
            grid_spec[
                row_index,
                2,
            ]
        )

        cipher_axis.imshow(
            data["cipher_rgb_u8"]
        )

        cipher_axis.axis("off")

        # -------------------------------------------------
        # (d) Ciphertext RGB histogram
        # -------------------------------------------------

        cipher_hist_axis = figure.add_subplot(
            grid_spec[
                row_index,
                3,
            ],
            projection="3d",
        )

        plot_rgb_histogram_3d(
            cipher_hist_axis,
            data["cipher_rgb_u8"],
            cipher_histogram=True,
        )

        # -------------------------------------------------
        # (e) Decrypted image
        # -------------------------------------------------

        decrypted_axis = figure.add_subplot(
            grid_spec[
                row_index,
                4,
            ]
        )

        decrypted_axis.imshow(
            data["decrypted_rgb01"]
        )

        decrypted_axis.axis("off")

        if row_index == 1:
            bottom_axes = [
                plain_axis,
                plain_hist_axis,
                cipher_axis,
                cipher_hist_axis,
                decrypted_axis,
            ]

    # 先渲染，获取准确子图位置
    figure.canvas.draw()

    panel_labels = [
        "(a)",
        "(b)",
        "(c)",
        "(d)",
        "(e)",
    ]

    for axis, label in zip(
        bottom_axes,
        panel_labels,
    ):
        position = axis.get_position()

        center_x = (
            position.x0 + position.x1
        ) / 2.0

        figure.text(
            center_x,
            0.057,
            label,
            ha="center",
            va="center",
            fontsize=22,
        )

    png_path = (
        OUT_ROOT
        / "color_image_experiment_panel.png"
    )

    tiff_path = (
        OUT_ROOT
        / "color_image_experiment_panel.tiff"
    )

    pdf_path = (
        OUT_ROOT
        / "color_image_experiment_panel.pdf"
    )

    figure.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
        facecolor="white",
        transparent=False,
    )

    # 强制转换为兼容性更好的 RGB PNG
    with Image.open(png_path) as image:
        if image.mode == "RGBA":
            white_background = Image.new(
                "RGB",
                image.size,
                (255, 255, 255)
            )

            white_background.paste(
                image,
                mask=image.getchannel("A")
            )

            white_background.save(
                png_path,
                format="PNG",
                optimize=False
            )
        else:
            image.convert("RGB").save(
                png_path,
                format="PNG",
                optimize=False
            )

    figure.savefig(
        tiff_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
        pil_kwargs={
            "compression": "tiff_lzw"
        },
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.03,
    )

    plt.close(
        figure
    )

    print("\nComposite figure saved:")
    print(" ", png_path)
    print(" ", tiff_path)
    print(" ", pdf_path)


# =========================================================
# 8. Save CSV
# =========================================================

def save_result_csv(
    rows: list,
    csv_path: Path,
) -> None:
    """
    Save all experiment metrics.
    """
    fieldnames = [
        "image",
        "image_path",
        "cr",
        "psnr",
        "ssim",
        "entropy",
        "corr_h",
        "corr_v",
        "corr_d",
        "npcr",
        "uaci",
        "output_dir",
        "time_sec",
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
        writer.writerows(
            rows
        )


# =========================================================
# 9. Main
# =========================================================

def main():
    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_rows = []
    visualization_rows = []

    print("=" * 105)
    print(
        "Color-image encryption experiment "
        "using two COCO images"
    )
    print("=" * 105)

    for image_name, image_path in IMAGE_LIST:
        print(
            f"\nProcessing: {image_name}"
        )

        print(
            f"Input path: {image_path}"
        )

        if not Path(image_path).exists():
            print(
                f"[ERROR] Image not found: "
                f"{image_path}"
            )
            continue

        try:
            result_row, visualization_data = (
                run_one(
                    image_name,
                    image_path,
                )
            )

            result_rows.append(
                result_row
            )

            visualization_rows.append(
                visualization_data
            )

        except Exception as exception:
            print(
                f"[FAILED] {image_name}: "
                f"{exception}"
            )

    if result_rows:
        csv_path = (
            OUT_ROOT
            / "color_experiment_results.csv"
        )

        save_result_csv(
            result_rows,
            csv_path,
        )

        print(
            f"\nCSV saved to: {csv_path}"
        )

    if len(visualization_rows) == 2:
        create_color_experiment_panel(
            visualization_rows
        )

    else:
        print(
            "\n[WARNING] The 2×5 figure was not "
            "generated because two valid images "
            "were not successfully processed."
        )

    print("\n" + "=" * 105)
    print("Finished.")
    print(f"Output directory: {OUT_ROOT}")
    print("=" * 105)


if __name__ == "__main__":
    main()