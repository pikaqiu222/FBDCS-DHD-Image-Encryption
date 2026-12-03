# -*- coding: utf-8 -*-
"""
Cropping-attack robustness analysis for fdcs_dh_ref512.py

Test images:
    Cameraman, Peppers, Boat, Baboon

Cropping ratios:
    5%, 10%, 20%, 50%

Protocol:
    1. Encrypt each 512×512 plaintext image once at CR=0.90.
    2. Simulate ciphertext cropping by setting a contiguous bottom strip
       of the complex hologram to zero while keeping the original matrix size.
    3. Decrypt the attacked complex hologram using the correct Phi and key.
    4. Calculate PSNR, SSIM, and Pearson correlation between the plaintext
       and the recovered image.

Why use a bottom strip:
    The current encryption program embeds the encrypted high-frequency-mask
    bitstream sequentially into the 2-LSBs of the complex hologram. Cropping
    the bottom strip avoids the initial payload area in the current embedding
    order, so the experiment evaluates robustness of the holographic ciphertext
    payload rather than merely causing mask-bitstream decoding failure.

Outputs:
    results_cropping_attack/
        cropping_attack_results.csv
        cropping_attack_summary.csv
        cropping_attack_recovered_panel.png/.tiff/.pdf
        cropping_attack_cipher_panel.png/.tiff/.pdf
        cropping_attack_metric_curves.png/.tiff/.pdf
        <image_name>/
            plaintext.png
            baseline_decrypted.png
            original_cipher_phase.png
            crop_005_cipher_phase.png
            crop_005_decrypted.png
            crop_005_mask.png
            crop_005_hologram.npy
            ...

Run:
    python run_cropping_attack_analysis.py
"""

import csv
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")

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

CROP_RATIOS = [0.05, 0.10, 0.20, 0.50]

CR = 0.90
X0 = 0.123456
R = 3.99
SEED = 1234

FISTA_LAM = 2e-3
FISTA_ITERS = 400

OUTPUT_DIR = Path(
    r"E:\Pythonxm\xuanzejiami\results_cropping_attack"
)

# True：在裁剪区域的相位可视化图中显示黑色缺失区。
SHOW_CROPPED_REGION_AS_BLACK = True


# =========================================================
# 2. Basic helpers
# =========================================================

def ratio_tag(ratio: float) -> str:
    """Convert 0.05 to crop_005, 0.50 to crop_050."""
    return f"crop_{int(round(ratio * 100)):03d}"


def image01_to_u8(image01: np.ndarray) -> np.ndarray:
    return np.clip(
        np.rint(np.asarray(image01, dtype=np.float64) * 255.0),
        0,
        255,
    ).astype(np.uint8)


def save_gray_u8(path: Path, image_u8: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    success = cv2.imwrite(
        str(path),
        np.asarray(image_u8, dtype=np.uint8),
    )

    if not success:
        raise RuntimeError(f"Failed to save image: {path}")


def save_gray01(path: Path, image01: np.ndarray) -> None:
    save_gray_u8(path, image01_to_u8(image01))


def phase_cipher_u8(hologram: np.ndarray) -> np.ndarray:
    """
    Convert a complex hologram phase from [-pi, pi] to uint8 [0,255].
    """
    phase = np.angle(hologram)
    phase01 = (phase + np.pi) / (2.0 * np.pi)

    return np.clip(
        np.rint(phase01 * 255.0),
        0,
        255,
    ).astype(np.uint8)


def global_pearson_correlation(
    image_a01: np.ndarray,
    image_b01: np.ndarray,
) -> float:
    """
    Pearson correlation between two complete images.
    This is a recovery-similarity metric, not adjacent-pixel correlation.
    """
    x = np.asarray(image_a01, dtype=np.float64).reshape(-1)
    y = np.asarray(image_b01, dtype=np.float64).reshape(-1)

    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])


# =========================================================
# 3. Cropping attack
# =========================================================

def estimate_embedded_payload_pixels(
    hologram_shape: Tuple[int, int],
    payload_bits: int,
) -> Dict[str, int]:
    """
    The current embed_2lsb_fixedpoint() stores:
        first 2*H.size bits in the real part,
        remaining bits in the imaginary part.

    Each complex-field element carries two bits in one component.
    """
    total_pixels = int(np.prod(hologram_shape))
    real_capacity_bits = 2 * total_pixels

    real_bits = min(int(payload_bits), real_capacity_bits)
    imag_bits = max(0, int(payload_bits) - real_capacity_bits)

    real_payload_pixels = int(math.ceil(real_bits / 2.0))
    imag_payload_pixels = int(math.ceil(imag_bits / 2.0))

    return {
        "total_pixels": total_pixels,
        "real_capacity_bits": real_capacity_bits,
        "real_payload_pixels": real_payload_pixels,
        "imag_payload_pixels": imag_payload_pixels,
    }


def apply_bottom_strip_crop(
    hologram: np.ndarray,
    crop_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """
    Simulate a cropping attack by zeroing a contiguous bottom strip.

    The matrix shape is retained because the inverse Fresnel transform
    requires the original hologram dimensions.

    crop_ratio denotes the removed area ratio of the ciphertext plane.
    """
    if not (0.0 < crop_ratio < 1.0):
        raise ValueError(
            f"crop_ratio must be in (0,1), but got {crop_ratio}"
        )

    height, width = hologram.shape

    crop_rows = max(
        1,
        int(round(height * crop_ratio)),
    )
    crop_rows = min(crop_rows, height - 1)

    row_start = height - crop_rows

    attacked = np.array(
        hologram,
        dtype=np.complex128,
        copy=True,
    )

    attacked[row_start:height, :] = 0.0 + 0.0j

    crop_mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )
    crop_mask[row_start:height, :] = 255

    removed_pixels = int(crop_rows * width)
    total_pixels = int(height * width)

    information = {
        "height": int(height),
        "width": int(width),
        "row_start": int(row_start),
        "row_end": int(height),
        "column_start": 0,
        "column_end": int(width),
        "crop_rows": int(crop_rows),
        "removed_pixels": removed_pixels,
        "total_pixels": total_pixels,
        "actual_crop_ratio": float(
            removed_pixels / total_pixels
        ),
        "minimum_cropped_flat_index": int(
            row_start * width
        ),
    }

    return attacked, crop_mask, information


def validate_payload_not_cropped(
    key_struct: dict,
    hologram_shape: Tuple[int, int],
    crop_information: Dict[str, int],
) -> Dict[str, int]:
    """
    Verify that the selected bottom-strip cropping region does not overlap
    the sequential 2-LSB payload positions.

    This check is necessary because corruption of the embedded Huffman/RLE
    mask bitstream can stop decryption before holographic reconstruction.
    """
    payload_bits = int(
        key_struct["mask_plain_len"]
    )

    payload_info = estimate_embedded_payload_pixels(
        hologram_shape,
        payload_bits,
    )

    min_cropped_index = int(
        crop_information[
            "minimum_cropped_flat_index"
        ]
    )

    real_payload_pixels = int(
        payload_info["real_payload_pixels"]
    )

    imag_payload_pixels = int(
        payload_info["imag_payload_pixels"]
    )

    real_overlap = (
        real_payload_pixels > min_cropped_index
    )

    imag_overlap = (
        imag_payload_pixels > min_cropped_index
    )

    if real_overlap or imag_overlap:
        raise RuntimeError(
            "The requested crop overlaps the embedded mask payload. "
            f"payload_bits={payload_bits}, "
            f"real_payload_pixels={real_payload_pixels}, "
            f"imag_payload_pixels={imag_payload_pixels}, "
            f"minimum_cropped_flat_index={min_cropped_index}. "
            "Use a smaller crop ratio, distribute the mask payload "
            "with error correction/interleaving, or store it in a "
            "separately protected auxiliary channel."
        )

    payload_info["payload_bits"] = payload_bits
    payload_info["minimum_cropped_flat_index"] = (
        min_cropped_index
    )

    return payload_info


def create_attacked_phase_visualization(
    attacked_hologram: np.ndarray,
    crop_mask_u8: np.ndarray,
) -> np.ndarray:
    """
    Create a phase image for visualization.

    np.angle(0) equals 0, which maps to mid-gray. To make the cropped
    region visually explicit, the display image can set it to black.
    This changes only the visualization, not the attacked hologram used
    for decryption.
    """
    phase_u8 = phase_cipher_u8(
        attacked_hologram
    )

    if SHOW_CROPPED_REGION_AS_BLACK:
        phase_u8 = phase_u8.copy()
        phase_u8[crop_mask_u8 > 0] = 0

    return phase_u8


# =========================================================
# 4. One-image experiment
# =========================================================

def run_one_image(
    image_name: str,
    image_path: str,
) -> Tuple[List[dict], dict]:
    image_output_dir = (
        OUTPUT_DIR / image_name.lower()
    )
    image_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n" + "-" * 105)
    print(f"Processing: {image_name}")
    print(f"Input path: {image_path}")

    plaintext = base.read_gray_512(
        image_path
    )

    save_gray01(
        image_output_dir / "plaintext.png",
        plaintext,
    )

    # -----------------------------------------------------
    # Original encryption
    # -----------------------------------------------------

    encryption_start = time.perf_counter()

    hologram, phi, key_struct = base.encrypt(
        plaintext,
        cr=CR,
        x0=X0,
        r=R,
        seed=SEED,
    )

    encryption_time = (
        time.perf_counter()
        - encryption_start
    )

    original_cipher_phase = phase_cipher_u8(
        hologram
    )

    save_gray_u8(
        image_output_dir
        / "original_cipher_phase.png",
        original_cipher_phase,
    )

    np.save(
        str(
            image_output_dir
            / "original_cipher_hologram.npy"
        ),
        hologram,
    )

    # -----------------------------------------------------
    # Baseline decryption without attack
    # -----------------------------------------------------

    baseline_start = time.perf_counter()

    baseline_decrypted = base.decrypt(
        hologram,
        phi,
        key_struct,
        fista_lam=FISTA_LAM,
        fista_iters=FISTA_ITERS,
    )

    baseline_time = (
        time.perf_counter()
        - baseline_start
    )

    baseline_psnr = float(
        base.psnr(
            plaintext,
            baseline_decrypted,
        )
    )

    baseline_ssim = float(
        base.ssim(
            plaintext,
            baseline_decrypted,
        )
    )

    baseline_corr = global_pearson_correlation(
        plaintext,
        baseline_decrypted,
    )

    save_gray01(
        image_output_dir
        / "baseline_decrypted.png",
        baseline_decrypted,
    )

    print(
        f"Baseline | "
        f"PSNR={baseline_psnr:.4f} dB | "
        f"SSIM={baseline_ssim:.6f} | "
        f"Corr={baseline_corr:.6f} | "
        f"Enc={encryption_time:.3f}s | "
        f"Dec={baseline_time:.3f}s"
    )

    result_rows: List[dict] = []

    visualization = {
        "image_name": image_name,
        "plaintext": plaintext,
        "baseline_decrypted": baseline_decrypted,
        "baseline_psnr": baseline_psnr,
        "baseline_ssim": baseline_ssim,
        "original_cipher_phase": (
            original_cipher_phase
        ),
        "attacked_cipher_phases": {},
        "attacked_decrypted": {},
        "metrics": {},
    }

    # -----------------------------------------------------
    # Cropping ratios
    # -----------------------------------------------------

    for crop_ratio in CROP_RATIOS:
        tag = ratio_tag(crop_ratio)

        attacked_hologram, crop_mask, crop_info = (
            apply_bottom_strip_crop(
                hologram,
                crop_ratio,
            )
        )

        payload_info = validate_payload_not_cropped(
            key_struct,
            hologram.shape,
            crop_info,
        )

        attacked_phase_u8 = (
            create_attacked_phase_visualization(
                attacked_hologram,
                crop_mask,
            )
        )

        save_gray_u8(
            image_output_dir
            / f"{tag}_cipher_phase.png",
            attacked_phase_u8,
        )

        save_gray_u8(
            image_output_dir
            / f"{tag}_mask.png",
            crop_mask,
        )

        np.save(
            str(
                image_output_dir
                / f"{tag}_hologram.npy"
            ),
            attacked_hologram,
        )

        decryption_start = time.perf_counter()

        status = "success"
        error_message = ""

        try:
            recovered = base.decrypt(
                attacked_hologram,
                phi,
                key_struct,
                fista_lam=FISTA_LAM,
                fista_iters=FISTA_ITERS,
            )

            psnr_value = float(
                base.psnr(
                    plaintext,
                    recovered,
                )
            )

            ssim_value = float(
                base.ssim(
                    plaintext,
                    recovered,
                )
            )

            correlation_value = (
                global_pearson_correlation(
                    plaintext,
                    recovered,
                )
            )

        except Exception as exception:
            status = "failed"
            error_message = str(exception)

            recovered = np.zeros_like(
                plaintext,
                dtype=np.float64,
            )

            psnr_value = float("nan")
            ssim_value = float("nan")
            correlation_value = float("nan")

        decryption_time = (
            time.perf_counter()
            - decryption_start
        )

        save_gray01(
            image_output_dir
            / f"{tag}_decrypted.png",
            recovered,
        )

        actual_ratio = float(
            crop_info["actual_crop_ratio"]
        )

        print(
            f"Crop target={crop_ratio * 100:5.1f}% | "
            f"actual={actual_ratio * 100:7.4f}% | "
            f"rows={crop_info['crop_rows']:3d} | "
            f"PSNR={psnr_value:8.4f} dB | "
            f"SSIM={ssim_value:9.6f} | "
            f"Corr={correlation_value:9.6f} | "
            f"Time={decryption_time:.3f}s | "
            f"{status}"
        )

        row = {
            "image": image_name,
            "image_path": image_path,
            "compression_ratio": CR,
            "crop_location": "bottom_strip",
            "target_crop_ratio": crop_ratio,
            "target_crop_percent": (
                crop_ratio * 100.0
            ),
            "actual_crop_ratio": actual_ratio,
            "actual_crop_percent": (
                actual_ratio * 100.0
            ),
            "hologram_height": (
                crop_info["height"]
            ),
            "hologram_width": (
                crop_info["width"]
            ),
            "crop_row_start": (
                crop_info["row_start"]
            ),
            "crop_row_end": (
                crop_info["row_end"]
            ),
            "crop_rows": (
                crop_info["crop_rows"]
            ),
            "removed_pixels": (
                crop_info["removed_pixels"]
            ),
            "total_cipher_pixels": (
                crop_info["total_pixels"]
            ),
            "mask_payload_bits": (
                payload_info["payload_bits"]
            ),
            "real_payload_pixels": (
                payload_info[
                    "real_payload_pixels"
                ]
            ),
            "imag_payload_pixels": (
                payload_info[
                    "imag_payload_pixels"
                ]
            ),
            "baseline_psnr_db": baseline_psnr,
            "baseline_ssim": baseline_ssim,
            "baseline_correlation": baseline_corr,
            "attacked_psnr_db": psnr_value,
            "attacked_ssim": ssim_value,
            "attacked_correlation": (
                correlation_value
            ),
            "psnr_drop_db": (
                baseline_psnr - psnr_value
                if np.isfinite(psnr_value)
                else float("nan")
            ),
            "ssim_drop": (
                baseline_ssim - ssim_value
                if np.isfinite(ssim_value)
                else float("nan")
            ),
            "encryption_time_sec": (
                encryption_time
            ),
            "decryption_time_sec": (
                decryption_time
            ),
            "status": status,
            "error": error_message,
            "output_dir": str(
                image_output_dir
            ),
        }

        result_rows.append(row)

        visualization[
            "attacked_cipher_phases"
        ][crop_ratio] = attacked_phase_u8

        visualization[
            "attacked_decrypted"
        ][crop_ratio] = recovered

        visualization[
            "metrics"
        ][crop_ratio] = {
            "psnr": psnr_value,
            "ssim": ssim_value,
            "correlation": correlation_value,
            "actual_crop_ratio": actual_ratio,
            "status": status,
        }

    return result_rows, visualization


# =========================================================
# 5. CSV saving
# =========================================================

def save_detailed_csv(
    result_rows: List[dict],
) -> Path:
    csv_path = (
        OUTPUT_DIR
        / "cropping_attack_results.csv"
    )

    fieldnames = [
        "image",
        "image_path",
        "compression_ratio",
        "crop_location",
        "target_crop_ratio",
        "target_crop_percent",
        "actual_crop_ratio",
        "actual_crop_percent",
        "hologram_height",
        "hologram_width",
        "crop_row_start",
        "crop_row_end",
        "crop_rows",
        "removed_pixels",
        "total_cipher_pixels",
        "mask_payload_bits",
        "real_payload_pixels",
        "imag_payload_pixels",
        "baseline_psnr_db",
        "baseline_ssim",
        "baseline_correlation",
        "attacked_psnr_db",
        "attacked_ssim",
        "attacked_correlation",
        "psnr_drop_db",
        "ssim_drop",
        "encryption_time_sec",
        "decryption_time_sec",
        "status",
        "error",
        "output_dir",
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
        writer.writerows(result_rows)

    return csv_path


def save_summary_csv(
    result_rows: List[dict],
) -> Path:
    summary_path = (
        OUTPUT_DIR
        / "cropping_attack_summary.csv"
    )

    summary_rows = []

    for ratio in CROP_RATIOS:
        valid_rows = [
            row
            for row in result_rows
            if abs(
                row["target_crop_ratio"] - ratio
            ) < 1e-12
            and row["status"] == "success"
        ]

        psnr_values = np.array(
            [
                row["attacked_psnr_db"]
                for row in valid_rows
            ],
            dtype=np.float64,
        )

        ssim_values = np.array(
            [
                row["attacked_ssim"]
                for row in valid_rows
            ],
            dtype=np.float64,
        )

        corr_values = np.array(
            [
                row["attacked_correlation"]
                for row in valid_rows
            ],
            dtype=np.float64,
        )

        actual_values = np.array(
            [
                row["actual_crop_percent"]
                for row in valid_rows
            ],
            dtype=np.float64,
        )

        if valid_rows:
            summary_rows.append(
                {
                    "target_crop_percent": (
                        ratio * 100.0
                    ),
                    "mean_actual_crop_percent": float(
                        np.mean(actual_values)
                    ),
                    "successful_images": len(
                        valid_rows
                    ),
                    "mean_psnr_db": float(
                        np.mean(psnr_values)
                    ),
                    "std_psnr_db": float(
                        np.std(psnr_values, ddof=0)
                    ),
                    "mean_ssim": float(
                        np.mean(ssim_values)
                    ),
                    "std_ssim": float(
                        np.std(ssim_values, ddof=0)
                    ),
                    "mean_correlation": float(
                        np.mean(corr_values)
                    ),
                    "std_correlation": float(
                        np.std(corr_values, ddof=0)
                    ),
                }
            )
        else:
            summary_rows.append(
                {
                    "target_crop_percent": (
                        ratio * 100.0
                    ),
                    "mean_actual_crop_percent": (
                        float("nan")
                    ),
                    "successful_images": 0,
                    "mean_psnr_db": float("nan"),
                    "std_psnr_db": float("nan"),
                    "mean_ssim": float("nan"),
                    "std_ssim": float("nan"),
                    "mean_correlation": float("nan"),
                    "std_correlation": float("nan"),
                }
            )

    fieldnames = [
        "target_crop_percent",
        "mean_actual_crop_percent",
        "successful_images",
        "mean_psnr_db",
        "std_psnr_db",
        "mean_ssim",
        "std_ssim",
        "mean_correlation",
        "std_correlation",
    ]

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    return summary_path


# =========================================================
# 6. Figure saving
# =========================================================

def save_figure(
    figure: plt.Figure,
    filename_stem: str,
) -> Tuple[Path, Path, Path]:
    png_path = (
        OUTPUT_DIR / f"{filename_stem}.png"
    )
    tiff_path = (
        OUTPUT_DIR / f"{filename_stem}.tiff"
    )
    pdf_path = (
        OUTPUT_DIR / f"{filename_stem}.pdf"
    )

    common_options = {
        "bbox_inches": "tight",
        "pad_inches": 0.04,
        "facecolor": "white",
        "transparent": False,
    }

    figure.savefig(
        png_path,
        dpi=600,
        **common_options,
    )

    figure.savefig(
        tiff_path,
        dpi=600,
        **common_options,
    )

    figure.savefig(
        pdf_path,
        **common_options,
    )

    # Rewrite PNG as a conventional three-channel image for
    # compatibility with some Windows image viewers.
    image_bgr = cv2.imread(
        str(png_path),
        cv2.IMREAD_COLOR,
    )

    if image_bgr is not None:
        cv2.imwrite(
            str(png_path),
            image_bgr,
        )

    return png_path, tiff_path, pdf_path


# =========================================================
# 7. Recovered-image panel
# =========================================================

def create_recovered_panel(
    visualization_rows: List[dict],
) -> Tuple[Path, Path, Path]:
    """
    Four rows × five columns:
        plaintext, recovered under 5%, 10%, 20%, and 50% cropping.
    """
    plt.rcParams["font.family"] = (
        "Times New Roman"
    )
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    nrows = len(visualization_rows)
    ncols = 1 + len(CROP_RATIOS)

    figure, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(14.5, 11.0),
        dpi=300,
        squeeze=False,
    )

    column_titles = (
        ["Plaintext"]
        + [
            f"{int(round(ratio * 100))}% cropping"
            for ratio in CROP_RATIOS
        ]
    )

    for row_index, data in enumerate(
        visualization_rows
    ):
        display_images = [
            data["plaintext"]
        ] + [
            data["attacked_decrypted"][ratio]
            for ratio in CROP_RATIOS
        ]

        for column_index, image in enumerate(
            display_images
        ):
            axis = axes[
                row_index,
                column_index,
            ]

            axis.imshow(
                image,
                cmap="gray",
                vmin=0.0,
                vmax=1.0,
            )
            axis.axis("off")

            if row_index == 0:
                axis.set_title(
                    column_titles[column_index],
                    fontsize=14,
                    pad=8,
                )

            if column_index == 0:
                axis.text(
                    -0.075,
                    0.5,
                    data["image_name"],
                    transform=axis.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=13,
                )

            if column_index > 0:
                ratio = CROP_RATIOS[
                    column_index - 1
                ]
                metric = data["metrics"][ratio]

                axis.text(
                    0.5,
                    -0.055,
                    (
                        f"PSNR={metric['psnr']:.2f} dB, "
                        f"SSIM={metric['ssim']:.4f}"
                    ),
                    transform=axis.transAxes,
                    ha="center",
                    va="top",
                    fontsize=9.5,
                )

    plt.subplots_adjust(
        left=0.055,
        right=0.99,
        top=0.95,
        bottom=0.05,
        wspace=0.035,
        hspace=0.16,
    )

    return save_figure(
        figure,
        "cropping_attack_recovered_panel",
    )


# =========================================================
# 8. Attacked-cipher panel
# =========================================================

def create_cipher_panel(
    visualization_rows: List[dict],
) -> Tuple[Path, Path, Path]:
    """
    Four rows × four columns:
        attacked cipher phase images under 5%, 10%, 20%, and 50% cropping.
    """
    plt.rcParams["font.family"] = (
        "Times New Roman"
    )
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    nrows = len(visualization_rows)
    ncols = len(CROP_RATIOS)

    figure, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(11.8, 11.0),
        dpi=300,
        squeeze=False,
    )

    for row_index, data in enumerate(
        visualization_rows
    ):
        for column_index, ratio in enumerate(
            CROP_RATIOS
        ):
            axis = axes[
                row_index,
                column_index,
            ]

            axis.imshow(
                data[
                    "attacked_cipher_phases"
                ][ratio],
                cmap="gray",
                vmin=0,
                vmax=255,
            )
            axis.axis("off")

            if row_index == 0:
                axis.set_title(
                    (
                        f"{int(round(ratio * 100))}% "
                        f"cropping"
                    ),
                    fontsize=14,
                    pad=8,
                )

            if column_index == 0:
                axis.text(
                    -0.075,
                    0.5,
                    data["image_name"],
                    transform=axis.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=13,
                )

    plt.subplots_adjust(
        left=0.06,
        right=0.99,
        top=0.95,
        bottom=0.035,
        wspace=0.025,
        hspace=0.10,
    )

    return save_figure(
        figure,
        "cropping_attack_cipher_panel",
    )


# =========================================================
# 9. Metric curves
# =========================================================

def create_metric_curves(
    result_rows: List[dict],
) -> Tuple[Path, Path, Path]:
    plt.rcParams["font.family"] = (
        "Times New Roman"
    )
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12.8, 5.1),
        dpi=300,
    )

    psnr_axis, ssim_axis = axes

    x_values = np.array(
        [
            ratio * 100.0
            for ratio in CROP_RATIOS
        ],
        dtype=np.float64,
    )

    for image_name, _ in IMAGE_LIST:
        image_rows = [
            row
            for row in result_rows
            if row["image"] == image_name
            and row["status"] == "success"
        ]

        image_rows = sorted(
            image_rows,
            key=lambda row: (
                row["target_crop_ratio"]
            ),
        )

        if len(image_rows) != len(CROP_RATIOS):
            continue

        psnr_values = np.array(
            [
                row["attacked_psnr_db"]
                for row in image_rows
            ],
            dtype=np.float64,
        )

        ssim_values = np.array(
            [
                row["attacked_ssim"]
                for row in image_rows
            ],
            dtype=np.float64,
        )

        psnr_axis.plot(
            x_values,
            psnr_values,
            marker="o",
            linewidth=1.6,
            markersize=5.5,
            label=image_name,
        )

        ssim_axis.plot(
            x_values,
            ssim_values,
            marker="o",
            linewidth=1.6,
            markersize=5.5,
            label=image_name,
        )

    psnr_axis.set_xlabel(
        "Cropping ratio (%)",
        fontsize=13,
    )
    psnr_axis.set_ylabel(
        "PSNR (dB)",
        fontsize=13,
    )

    ssim_axis.set_xlabel(
        "Cropping ratio (%)",
        fontsize=13,
    )
    ssim_axis.set_ylabel(
        "SSIM",
        fontsize=13,
    )

    for axis in axes:
        axis.set_xticks(x_values)

        axis.grid(
            True,
            linestyle="--",
            linewidth=0.6,
            alpha=0.35,
        )

        axis.tick_params(
            axis="both",
            direction="in",
            top=True,
            right=True,
            labelsize=11,
        )

        axis.legend(
            loc="best",
            fontsize=9.5,
            frameon=True,
            fancybox=False,
            edgecolor="black",
        )

        for spine in axis.spines.values():
            spine.set_linewidth(1.0)

    figure.text(
        0.285,
        0.025,
        "(a)",
        ha="center",
        va="center",
        fontsize=17,
    )

    figure.text(
        0.755,
        0.025,
        "(b)",
        ha="center",
        va="center",
        fontsize=17,
    )

    plt.subplots_adjust(
        left=0.075,
        right=0.985,
        top=0.97,
        bottom=0.16,
        wspace=0.19,
    )

    return save_figure(
        figure,
        "cropping_attack_metric_curves",
    )


# =========================================================
# 10. Main
# =========================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_result_rows: List[dict] = []
    all_visualization_rows: List[dict] = []

    print("=" * 105)
    print(
        "Cropping-attack analysis: "
        "Cameraman, Peppers, Boat and Baboon"
    )
    print(
        "Cropping ratios: "
        "5%, 10%, 20%, 50%"
    )
    print(
        "Attack region: contiguous bottom strip "
        "of the complex hologram"
    )
    print("=" * 105)

    for image_name, image_path in IMAGE_LIST:
        if not Path(image_path).exists():
            print(
                f"\n[ERROR] Image not found: "
                f"{image_path}"
            )
            continue

        try:
            rows, visualization = run_one_image(
                image_name,
                image_path,
            )

            all_result_rows.extend(rows)
            all_visualization_rows.append(
                visualization
            )

        except Exception as exception:
            print(
                f"\n[FAILED] {image_name}: "
                f"{exception}"
            )

    if not all_result_rows:
        raise RuntimeError(
            "No cropping-attack experiment "
            "was completed successfully."
        )

    detailed_csv = save_detailed_csv(
        all_result_rows
    )

    summary_csv = save_summary_csv(
        all_result_rows
    )

    print("\nCreating recovered-image panel...")
    recovered_paths = create_recovered_panel(
        all_visualization_rows
    )
    plt.close("all")

    print("Creating attacked-cipher panel...")
    cipher_paths = create_cipher_panel(
        all_visualization_rows
    )
    plt.close("all")

    print("Creating metric curves...")
    metric_paths = create_metric_curves(
        all_result_rows
    )
    plt.close("all")

    print("\n" + "=" * 105)
    print("Finished.")
    print("\nCSV files:")
    print(" ", detailed_csv)
    print(" ", summary_csv)

    print("\nRecovered-image panel:")
    for path in recovered_paths:
        print(" ", path)

    print("\nAttacked-cipher panel:")
    for path in cipher_paths:
        print(" ", path)

    print("\nMetric curves:")
    for path in metric_paths:
        print(" ", path)

    print("\nOutput directory:")
    print(" ", OUTPUT_DIR)
    print("=" * 105)


if __name__ == "__main__":
    main()
