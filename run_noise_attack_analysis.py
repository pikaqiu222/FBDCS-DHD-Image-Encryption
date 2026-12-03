# -*- coding: utf-8 -*-
"""
Salt-and-pepper noise attack analysis for fdcs_dh_ref512.py

Test images:
    Cameraman
    Peppers
    Boat
    Baboon

Noise densities:
    0.001, 0.01, 0.1, 0.5

Experimental protocol:
    1. Encrypt the plaintext image once at CR=0.90.
    2. Extract and temporarily preserve the encrypted high-frequency-mask
       payload embedded in the 2-LSBs of the complex hologram.
    3. Clear the 2-LSBs and add salt-and-pepper noise to the phase plane
       of the complex holographic ciphertext.
    4. Re-embed the unchanged mask payload.
    5. Decrypt the attacked complex hologram using the correct key and Phi.
    6. Calculate PSNR, SSIM, and global Pearson correlation.

Important:
    The present encryption program embeds a Huffman/RLE mask bitstream in
    the 2-LSBs of the complex hologram. Directly replacing arbitrary complex
    samples may corrupt this fragile auxiliary bitstream and cause decoding
    failure before holographic reconstruction begins. Therefore, this script
    preserves and re-embeds the original payload so that the experiment
    evaluates the robustness of the holographic ciphertext body to phase
    salt-and-pepper noise. This condition must be stated in the paper.

Outputs:
    results_noise_attack/
        noise_attack_results.csv
        noise_attack_summary.csv
        noise_attack_recovered_panel.png/.tiff/.pdf
        noise_attack_cipher_panel.png/.tiff/.pdf
        noise_attack_metric_curves.png/.tiff/.pdf
        <image_name>/
            plaintext.png
            baseline_decrypted.png
            original_cipher_phase.png
            noise_0001_cipher_phase.png
            noise_0001_decrypted.png
            noise_0001_mask.png
            noise_0001_hologram.npy
            ...

Run:
    python run_noise_attack_analysis.py
"""

import csv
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

# Consistent with the commonly used noise-density settings
# in comparable image-encryption experiments.
NOISE_DENSITIES = [
    0.001,
    0.01,
    0.10,
    0.50,
]

CR = 0.90
X0 = 0.123456
R = 3.99
SEED = 1234

FISTA_LAM = 2e-3
FISTA_ITERS = 400

OUTPUT_DIR = Path(
    r"E:\Pythonxm\xuanzejiami\results_noise_attack"
)

# Set to True to preserve the embedded high-frequency-mask payload.
# This is required for a fair holographic-body robustness test.
PRESERVE_MASK_PAYLOAD = True


# =========================================================
# 2. Basic helpers
# =========================================================

def density_tag(density: float) -> str:
    """
    Examples:
        0.001 -> noise_0001
        0.01  -> noise_0010
        0.10  -> noise_0100
        0.50  -> noise_0500
    """
    return f"noise_{int(round(density * 1000)):04d}"


def image01_to_u8(
    image01: np.ndarray,
) -> np.ndarray:
    return np.clip(
        np.rint(
            np.asarray(
                image01,
                dtype=np.float64,
            ) * 255.0
        ),
        0,
        255,
    ).astype(np.uint8)


def save_gray_u8(
    path: Path,
    image_u8: np.ndarray,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = cv2.imwrite(
        str(path),
        np.asarray(
            image_u8,
            dtype=np.uint8,
        ),
    )

    if not success:
        raise RuntimeError(
            f"Failed to save image: {path}"
        )


def save_gray01(
    path: Path,
    image01: np.ndarray,
) -> None:
    save_gray_u8(
        path,
        image01_to_u8(image01),
    )


def phase_to_u8(
    phase: np.ndarray,
) -> np.ndarray:
    """
    Map phase from [-pi, pi] to uint8 [0,255].
    """
    phase01 = (
        np.asarray(
            phase,
            dtype=np.float64,
        ) + np.pi
    ) / (
        2.0 * np.pi
    )

    return np.clip(
        np.rint(
            phase01 * 255.0
        ),
        0,
        255,
    ).astype(np.uint8)


def phase_cipher_u8(
    hologram: np.ndarray,
) -> np.ndarray:
    return phase_to_u8(
        np.angle(hologram)
    )


def global_pearson_correlation(
    image_a01: np.ndarray,
    image_b01: np.ndarray,
) -> float:
    """
    Pearson correlation between the complete plaintext and recovered image.

    This is an image-recovery similarity metric, not an adjacent-pixel
    correlation coefficient.
    """
    x = np.asarray(
        image_a01,
        dtype=np.float64,
    ).reshape(-1)

    y = np.asarray(
        image_b01,
        dtype=np.float64,
    ).reshape(-1)

    if (
        np.std(x) < 1e-12
        or np.std(y) < 1e-12
    ):
        return 0.0

    return float(
        np.corrcoef(x, y)[0, 1]
    )


# =========================================================
# 3. Phase-domain salt-and-pepper noise
# =========================================================

def add_phase_salt_pepper_noise(
    clean_hologram: np.ndarray,
    density: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Add salt-and-pepper noise to the phase plane of a complex hologram.

    The amplitude is retained:
        H = A * exp(j*phi)

    For randomly selected phase samples:
        pepper -> -pi
        salt   -> +pi-epsilon

    Parameters
    ----------
    clean_hologram:
        Complex hologram after clearing the embedded 2-LSB payload.
    density:
        Fraction of complex samples affected by noise.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    noisy_hologram:
        Complex hologram after phase salt-and-pepper attack.
    noise_mask_u8:
        Binary mask showing attacked positions.
    information:
        Detailed noise statistics.
    """
    if not (0.0 <= density <= 1.0):
        raise ValueError(
            f"density must be in [0,1], got {density}"
        )

    amplitude = np.abs(
        clean_hologram
    ).astype(np.float64)

    original_phase = np.angle(
        clean_hologram
    ).astype(np.float64)

    noisy_phase = original_phase.copy()

    total_samples = int(
        noisy_phase.size
    )

    noisy_sample_count = int(
        round(
            density * total_samples
        )
    )

    noisy_sample_count = max(
        0,
        min(
            noisy_sample_count,
            total_samples,
        ),
    )

    rng = np.random.default_rng(
        seed
    )

    flat_phase = noisy_phase.reshape(-1)

    noise_mask_flat = np.zeros(
        total_samples,
        dtype=np.uint8,
    )

    if noisy_sample_count > 0:
        selected_indices = rng.choice(
            total_samples,
            size=noisy_sample_count,
            replace=False,
        )

        rng.shuffle(
            selected_indices
        )

        pepper_count = (
            noisy_sample_count // 2
        )

        salt_count = (
            noisy_sample_count
            - pepper_count
        )

        pepper_indices = (
            selected_indices[
                :pepper_count
            ]
        )

        salt_indices = (
            selected_indices[
                pepper_count:
            ]
        )

        # Pepper corresponds to gray level 0 after phase visualization.
        flat_phase[
            pepper_indices
        ] = -np.pi

        # Use a value infinitesimally below +pi to avoid wrap ambiguity.
        flat_phase[
            salt_indices
        ] = np.nextafter(
            np.pi,
            0.0,
        )

        noise_mask_flat[
            selected_indices
        ] = 255

    else:
        pepper_count = 0
        salt_count = 0

    noisy_phase = flat_phase.reshape(
        original_phase.shape
    )

    noisy_hologram = (
        amplitude
        * np.exp(
            1j * noisy_phase
        )
    )

    original_phase_u8 = phase_to_u8(
        original_phase
    )

    noisy_phase_u8 = phase_to_u8(
        noisy_phase
    )

    changed_phase_pixels = int(
        np.sum(
            original_phase_u8
            != noisy_phase_u8
        )
    )

    actual_changed_density = float(
        changed_phase_pixels
        / total_samples
    )

    noise_mask_u8 = noise_mask_flat.reshape(
        original_phase.shape
    )

    information = {
        "target_density": float(
            density
        ),
        "total_samples": int(
            total_samples
        ),
        "selected_noisy_samples": int(
            noisy_sample_count
        ),
        "pepper_samples": int(
            pepper_count
        ),
        "salt_samples": int(
            salt_count
        ),
        "changed_phase_pixels": int(
            changed_phase_pixels
        ),
        "actual_changed_density": float(
            actual_changed_density
        ),
    }

    return (
        noisy_hologram,
        noise_mask_u8,
        information,
    )


def attack_cipher_hologram(
    cipher_hologram: np.ndarray,
    key_struct: dict,
    density: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Apply phase salt-and-pepper noise to the complex ciphertext.

    When PRESERVE_MASK_PAYLOAD is True:
        1. Extract the encrypted mask payload.
        2. Clear the embedded 2-LSBs.
        3. Attack the clean complex hologram phase.
        4. Re-embed the same payload.

    This avoids conflating holographic noise robustness with auxiliary
    Huffman/RLE payload corruption.
    """
    payload_length = int(
        key_struct[
            "mask_plain_len"
        ]
    )

    if PRESERVE_MASK_PAYLOAD:
        encrypted_payload = (
            base.extract_2lsb_fixedpoint(
                cipher_hologram,
                payload_length,
            )
        )

        clean_hologram = (
            base.clear_2lsb_fixedpoint(
                cipher_hologram
            )
        )

        (
            noisy_clean_hologram,
            noise_mask_u8,
            noise_information,
        ) = add_phase_salt_pepper_noise(
            clean_hologram,
            density=density,
            seed=seed,
        )

        attacked_cipher_hologram = (
            base.embed_2lsb_fixedpoint(
                noisy_clean_hologram,
                encrypted_payload,
            )
        )

        # Verify that the encrypted payload is exactly preserved.
        extracted_after_attack = (
            base.extract_2lsb_fixedpoint(
                attacked_cipher_hologram,
                payload_length,
            )
        )

        payload_preserved = (
            extracted_after_attack
            == encrypted_payload
        )

        if not payload_preserved:
            raise RuntimeError(
                "The encrypted mask payload was not preserved "
                "after the noise attack."
            )

        noise_information[
            "payload_length_bits"
        ] = int(
            payload_length
        )

        noise_information[
            "payload_preserved"
        ] = True

    else:
        # Direct full-cipher attack. This mode is likely to corrupt the
        # embedded 2-LSB payload and may cause Huffman/RLE decoding failure.
        (
            attacked_cipher_hologram,
            noise_mask_u8,
            noise_information,
        ) = add_phase_salt_pepper_noise(
            cipher_hologram,
            density=density,
            seed=seed,
        )

        noise_information[
            "payload_length_bits"
        ] = int(
            payload_length
        )

        noise_information[
            "payload_preserved"
        ] = False

    return (
        attacked_cipher_hologram,
        noise_mask_u8,
        noise_information,
    )


# =========================================================
# 4. One-image experiment
# =========================================================

def run_one_image(
    image_name: str,
    image_path: str,
    image_index: int,
) -> Tuple[List[dict], dict]:
    image_output_dir = (
        OUTPUT_DIR
        / image_name.lower()
    )

    image_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\n"
        + "-" * 112
    )

    print(
        f"Processing: {image_name}"
    )

    print(
        f"Input path: {image_path}"
    )

    plaintext = base.read_gray_512(
        image_path
    )

    save_gray01(
        image_output_dir
        / "plaintext.png",
        plaintext,
    )

    # -----------------------------------------------------
    # Original encryption
    # -----------------------------------------------------

    encryption_start = (
        time.perf_counter()
    )

    (
        cipher_hologram,
        phi,
        key_struct,
    ) = base.encrypt(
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

    original_cipher_phase_u8 = (
        phase_cipher_u8(
            cipher_hologram
        )
    )

    save_gray_u8(
        image_output_dir
        / "original_cipher_phase.png",
        original_cipher_phase_u8,
    )

    np.save(
        str(
            image_output_dir
            / "original_cipher_hologram.npy"
        ),
        cipher_hologram,
    )

    # -----------------------------------------------------
    # Baseline decryption
    # -----------------------------------------------------

    baseline_start = (
        time.perf_counter()
    )

    baseline_decrypted = base.decrypt(
        cipher_hologram,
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

    baseline_correlation = (
        global_pearson_correlation(
            plaintext,
            baseline_decrypted,
        )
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
        f"Corr={baseline_correlation:.6f} | "
        f"Enc={encryption_time:.3f}s | "
        f"Dec={baseline_time:.3f}s"
    )

    result_rows: List[dict] = []

    visualization = {
        "image_name": image_name,
        "plaintext": plaintext,
        "baseline_decrypted": (
            baseline_decrypted
        ),
        "baseline_psnr": baseline_psnr,
        "baseline_ssim": baseline_ssim,
        "baseline_correlation": (
            baseline_correlation
        ),
        "original_cipher_phase_u8": (
            original_cipher_phase_u8
        ),
        "attacked_cipher_phase_u8": {},
        "noise_masks_u8": {},
        "recovered_images": {},
        "metrics": {},
    }

    # -----------------------------------------------------
    # Noise attacks
    # -----------------------------------------------------

    for density_index, density in enumerate(
        NOISE_DENSITIES
    ):
        tag = density_tag(
            density
        )

        noise_seed = (
            100000
            + image_index * 1000
            + density_index * 37
        )

        (
            attacked_cipher_hologram,
            noise_mask_u8,
            noise_information,
        ) = attack_cipher_hologram(
            cipher_hologram,
            key_struct,
            density=density,
            seed=noise_seed,
        )

        attacked_cipher_phase_u8 = (
            phase_cipher_u8(
                attacked_cipher_hologram
            )
        )

        save_gray_u8(
            image_output_dir
            / f"{tag}_cipher_phase.png",
            attacked_cipher_phase_u8,
        )

        save_gray_u8(
            image_output_dir
            / f"{tag}_mask.png",
            noise_mask_u8,
        )

        np.save(
            str(
                image_output_dir
                / f"{tag}_hologram.npy"
            ),
            attacked_cipher_hologram,
        )

        decryption_start = (
            time.perf_counter()
        )

        status = "success"
        error_message = ""

        try:
            recovered_image = base.decrypt(
                attacked_cipher_hologram,
                phi,
                key_struct,
                fista_lam=FISTA_LAM,
                fista_iters=FISTA_ITERS,
            )

            psnr_value = float(
                base.psnr(
                    plaintext,
                    recovered_image,
                )
            )

            ssim_value = float(
                base.ssim(
                    plaintext,
                    recovered_image,
                )
            )

            correlation_value = (
                global_pearson_correlation(
                    plaintext,
                    recovered_image,
                )
            )

        except Exception as exception:
            status = "failed"
            error_message = str(
                exception
            )

            recovered_image = (
                np.zeros_like(
                    plaintext,
                    dtype=np.float64,
                )
            )

            psnr_value = float(
                "nan"
            )

            ssim_value = float(
                "nan"
            )

            correlation_value = float(
                "nan"
            )

        decryption_time = (
            time.perf_counter()
            - decryption_start
        )

        save_gray01(
            image_output_dir
            / f"{tag}_decrypted.png",
            recovered_image,
        )

        actual_density = float(
            noise_information[
                "actual_changed_density"
            ]
        )

        print(
            f"Noise target={density:7.4f} | "
            f"actual={actual_density:7.4f} | "
            f"changed="
            f"{noise_information['changed_phase_pixels']}/"
            f"{noise_information['total_samples']} | "
            f"PSNR={psnr_value:8.4f} dB | "
            f"SSIM={ssim_value:9.6f} | "
            f"Corr={correlation_value:9.6f} | "
            f"Time={decryption_time:.3f}s | "
            f"{status}"
        )

        result_row = {
            "image": image_name,
            "image_path": image_path,
            "compression_ratio": CR,
            "noise_type": (
                "phase_salt_and_pepper"
            ),
            "payload_mode": (
                "preserved_and_reembedded"
                if PRESERVE_MASK_PAYLOAD
                else "direct_full_cipher"
            ),
            "target_noise_density": float(
                density
            ),
            "actual_changed_density": float(
                actual_density
            ),
            "total_cipher_samples": int(
                noise_information[
                    "total_samples"
                ]
            ),
            "selected_noisy_samples": int(
                noise_information[
                    "selected_noisy_samples"
                ]
            ),
            "changed_phase_pixels": int(
                noise_information[
                    "changed_phase_pixels"
                ]
            ),
            "pepper_samples": int(
                noise_information[
                    "pepper_samples"
                ]
            ),
            "salt_samples": int(
                noise_information[
                    "salt_samples"
                ]
            ),
            "payload_length_bits": int(
                noise_information[
                    "payload_length_bits"
                ]
            ),
            "payload_preserved": bool(
                noise_information[
                    "payload_preserved"
                ]
            ),
            "baseline_psnr_db": (
                baseline_psnr
            ),
            "baseline_ssim": (
                baseline_ssim
            ),
            "baseline_correlation": (
                baseline_correlation
            ),
            "attacked_psnr_db": (
                psnr_value
            ),
            "attacked_ssim": (
                ssim_value
            ),
            "attacked_correlation": (
                correlation_value
            ),
            "psnr_drop_db": (
                baseline_psnr
                - psnr_value
                if np.isfinite(
                    psnr_value
                )
                else float("nan")
            ),
            "ssim_drop": (
                baseline_ssim
                - ssim_value
                if np.isfinite(
                    ssim_value
                )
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

        result_rows.append(
            result_row
        )

        visualization[
            "attacked_cipher_phase_u8"
        ][density] = attacked_cipher_phase_u8

        visualization[
            "noise_masks_u8"
        ][density] = noise_mask_u8

        visualization[
            "recovered_images"
        ][density] = recovered_image

        visualization[
            "metrics"
        ][density] = {
            "psnr": psnr_value,
            "ssim": ssim_value,
            "correlation": correlation_value,
            "actual_density": (
                actual_density
            ),
            "status": status,
        }

    return (
        result_rows,
        visualization,
    )


# =========================================================
# 5. CSV saving
# =========================================================

def save_detailed_csv(
    result_rows: List[dict],
) -> Path:
    csv_path = (
        OUTPUT_DIR
        / "noise_attack_results.csv"
    )

    fieldnames = [
        "image",
        "image_path",
        "compression_ratio",
        "noise_type",
        "payload_mode",
        "target_noise_density",
        "actual_changed_density",
        "total_cipher_samples",
        "selected_noisy_samples",
        "changed_phase_pixels",
        "pepper_samples",
        "salt_samples",
        "payload_length_bits",
        "payload_preserved",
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
        writer.writerows(
            result_rows
        )

    return csv_path


def save_summary_csv(
    result_rows: List[dict],
) -> Path:
    summary_path = (
        OUTPUT_DIR
        / "noise_attack_summary.csv"
    )

    summary_rows = []

    for density in NOISE_DENSITIES:
        valid_rows = [
            row
            for row in result_rows
            if (
                abs(
                    row[
                        "target_noise_density"
                    ] - density
                ) < 1e-12
                and row["status"] == "success"
            )
        ]

        if valid_rows:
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
                    row[
                        "attacked_correlation"
                    ]
                    for row in valid_rows
                ],
                dtype=np.float64,
            )

            actual_density_values = (
                np.array(
                    [
                        row[
                            "actual_changed_density"
                        ]
                        for row in valid_rows
                    ],
                    dtype=np.float64,
                )
            )

            summary_rows.append(
                {
                    "target_noise_density": float(
                        density
                    ),
                    "mean_actual_density": float(
                        np.mean(
                            actual_density_values
                        )
                    ),
                    "successful_images": int(
                        len(valid_rows)
                    ),
                    "mean_psnr_db": float(
                        np.mean(
                            psnr_values
                        )
                    ),
                    "std_psnr_db": float(
                        np.std(
                            psnr_values,
                            ddof=0,
                        )
                    ),
                    "mean_ssim": float(
                        np.mean(
                            ssim_values
                        )
                    ),
                    "std_ssim": float(
                        np.std(
                            ssim_values,
                            ddof=0,
                        )
                    ),
                    "mean_correlation": float(
                        np.mean(
                            corr_values
                        )
                    ),
                    "std_correlation": float(
                        np.std(
                            corr_values,
                            ddof=0,
                        )
                    ),
                }
            )

        else:
            summary_rows.append(
                {
                    "target_noise_density": float(
                        density
                    ),
                    "mean_actual_density": float(
                        "nan"
                    ),
                    "successful_images": 0,
                    "mean_psnr_db": float(
                        "nan"
                    ),
                    "std_psnr_db": float(
                        "nan"
                    ),
                    "mean_ssim": float(
                        "nan"
                    ),
                    "std_ssim": float(
                        "nan"
                    ),
                    "mean_correlation": float(
                        "nan"
                    ),
                    "std_correlation": float(
                        "nan"
                    ),
                }
            )

    fieldnames = [
        "target_noise_density",
        "mean_actual_density",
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
        writer.writerows(
            summary_rows
        )

    return summary_path


# =========================================================
# 6. Figure saving
# =========================================================

def save_figure(
    figure: plt.Figure,
    filename_stem: str,
) -> Tuple[Path, Path, Path]:
    png_path = (
        OUTPUT_DIR
        / f"{filename_stem}.png"
    )

    tiff_path = (
        OUTPUT_DIR
        / f"{filename_stem}.tiff"
    )

    pdf_path = (
        OUTPUT_DIR
        / f"{filename_stem}.pdf"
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

    return (
        png_path,
        tiff_path,
        pdf_path,
    )


# =========================================================
# 7. Recovered-image panel
# =========================================================

def create_recovered_panel(
    visualization_rows: List[dict],
) -> Tuple[Path, Path, Path]:
    """
    Four rows × five columns:
        plaintext, recovered at densities 0.001, 0.01, 0.1, and 0.5.
    """
    plt.rcParams["font.family"] = (
        "Times New Roman"
    )

    plt.rcParams["mathtext.fontset"] = (
        "stix"
    )

    plt.rcParams["axes.unicode_minus"] = (
        False
    )

    number_of_rows = len(
        visualization_rows
    )

    number_of_columns = (
        1 + len(NOISE_DENSITIES)
    )

    figure, axes = plt.subplots(
        nrows=number_of_rows,
        ncols=number_of_columns,
        figsize=(14.5, 11.0),
        dpi=300,
        squeeze=False,
    )

    column_titles = (
        ["Plaintext"]
        + [
            f"Density={density:g}"
            for density in NOISE_DENSITIES
        ]
    )

    for row_index, data in enumerate(
        visualization_rows
    ):
        display_images = [
            data["plaintext"]
        ] + [
            data["recovered_images"][
                density
            ]
            for density in NOISE_DENSITIES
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

            axis.axis(
                "off"
            )

            if row_index == 0:
                axis.set_title(
                    column_titles[
                        column_index
                    ],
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
                density = (
                    NOISE_DENSITIES[
                        column_index - 1
                    ]
                )

                metric = data[
                    "metrics"
                ][density]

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
        "noise_attack_recovered_panel",
    )


# =========================================================
# 8. Attacked-cipher panel
# =========================================================

def create_cipher_panel(
    visualization_rows: List[dict],
) -> Tuple[Path, Path, Path]:
    """
    Four rows × four columns:
        attacked phase ciphertexts at four noise densities.
    """
    plt.rcParams["font.family"] = (
        "Times New Roman"
    )

    plt.rcParams["mathtext.fontset"] = (
        "stix"
    )

    plt.rcParams["axes.unicode_minus"] = (
        False
    )

    figure, axes = plt.subplots(
        nrows=len(
            visualization_rows
        ),
        ncols=len(
            NOISE_DENSITIES
        ),
        figsize=(11.8, 11.0),
        dpi=300,
        squeeze=False,
    )

    for row_index, data in enumerate(
        visualization_rows
    ):
        for (
            column_index,
            density,
        ) in enumerate(
            NOISE_DENSITIES
        ):
            axis = axes[
                row_index,
                column_index,
            ]

            axis.imshow(
                data[
                    "attacked_cipher_phase_u8"
                ][density],
                cmap="gray",
                vmin=0,
                vmax=255,
            )

            axis.axis(
                "off"
            )

            if row_index == 0:
                axis.set_title(
                    f"Density={density:g}",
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
        "noise_attack_cipher_panel",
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

    plt.rcParams["mathtext.fontset"] = (
        "stix"
    )

    plt.rcParams["axes.unicode_minus"] = (
        False
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12.8, 5.1),
        dpi=300,
    )

    psnr_axis, ssim_axis = axes

    x_values = np.arange(
        len(NOISE_DENSITIES),
        dtype=np.float64,
    )

    x_tick_labels = [
        f"{density:g}"
        for density in NOISE_DENSITIES
    ]

    for image_name, _ in IMAGE_LIST:
        image_rows = [
            row
            for row in result_rows
            if (
                row["image"] == image_name
                and row["status"] == "success"
            )
        ]

        image_rows = sorted(
            image_rows,
            key=lambda row: row[
                "target_noise_density"
            ],
        )

        if (
            len(image_rows)
            != len(NOISE_DENSITIES)
        ):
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
        "Salt-and-pepper noise density",
        fontsize=13,
    )

    psnr_axis.set_ylabel(
        "PSNR (dB)",
        fontsize=13,
    )

    ssim_axis.set_xlabel(
        "Salt-and-pepper noise density",
        fontsize=13,
    )

    ssim_axis.set_ylabel(
        "SSIM",
        fontsize=13,
    )

    for axis in axes:
        axis.set_xticks(
            x_values
        )

        axis.set_xticklabels(
            x_tick_labels
        )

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
            spine.set_linewidth(
                1.0
            )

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
        "noise_attack_metric_curves",
    )


# =========================================================
# 10. Console summary
# =========================================================

def print_summary_table(
    result_rows: List[dict],
) -> None:
    print(
        "\n"
        + "=" * 86
    )

    print(
        f"{'Density':>10s} | "
        f"{'Mean PSNR':>12s} | "
        f"{'Mean SSIM':>12s} | "
        f"{'Mean Corr':>12s} | "
        f"{'Success':>8s}"
    )

    print(
        "-" * 86
    )

    for density in NOISE_DENSITIES:
        valid_rows = [
            row
            for row in result_rows
            if (
                abs(
                    row[
                        "target_noise_density"
                    ] - density
                ) < 1e-12
                and row["status"] == "success"
            )
        ]

        if valid_rows:
            mean_psnr = float(
                np.mean(
                    [
                        row["attacked_psnr_db"]
                        for row in valid_rows
                    ]
                )
            )

            mean_ssim = float(
                np.mean(
                    [
                        row["attacked_ssim"]
                        for row in valid_rows
                    ]
                )
            )

            mean_corr = float(
                np.mean(
                    [
                        row[
                            "attacked_correlation"
                        ]
                        for row in valid_rows
                    ]
                )
            )

            print(
                f"{density:10.4f} | "
                f"{mean_psnr:12.4f} | "
                f"{mean_ssim:12.6f} | "
                f"{mean_corr:12.6f} | "
                f"{len(valid_rows):8d}"
            )

        else:
            print(
                f"{density:10.4f} | "
                f"{'NaN':>12s} | "
                f"{'NaN':>12s} | "
                f"{'NaN':>12s} | "
                f"{0:8d}"
            )

    print(
        "=" * 86
    )


# =========================================================
# 11. Main
# =========================================================

def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_result_rows: List[dict] = []
    all_visualization_rows: List[dict] = []

    print(
        "=" * 112
    )

    print(
        "Salt-and-pepper noise attack analysis: "
        "Cameraman, Peppers, Boat and Baboon"
    )

    print(
        "Noise densities: "
        "0.001, 0.01, 0.1 and 0.5"
    )

    print(
        "Attack domain: phase plane of the complex holographic ciphertext"
    )

    print(
        "Embedded mask payload: "
        + (
            "preserved and re-embedded"
            if PRESERVE_MASK_PAYLOAD
            else "directly exposed to noise"
        )
    )

    print(
        "=" * 112
    )

    for image_index, (
        image_name,
        image_path,
    ) in enumerate(IMAGE_LIST):
        if not Path(
            image_path
        ).exists():
            print(
                f"\n[ERROR] Image not found: "
                f"{image_path}"
            )
            continue

        try:
            (
                result_rows,
                visualization,
            ) = run_one_image(
                image_name,
                image_path,
                image_index,
            )

            all_result_rows.extend(
                result_rows
            )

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
            "No noise-attack experiment "
            "was completed successfully."
        )

    detailed_csv = save_detailed_csv(
        all_result_rows
    )

    summary_csv = save_summary_csv(
        all_result_rows
    )

    print_summary_table(
        all_result_rows
    )

    print(
        "\nCreating recovered-image panel..."
    )

    recovered_paths = (
        create_recovered_panel(
            all_visualization_rows
        )
    )

    plt.close(
        "all"
    )

    print(
        "Creating attacked-cipher panel..."
    )

    cipher_paths = create_cipher_panel(
        all_visualization_rows
    )

    plt.close(
        "all"
    )

    print(
        "Creating metric curves..."
    )

    metric_paths = create_metric_curves(
        all_result_rows
    )

    plt.close(
        "all"
    )

    print(
        "\n"
        + "=" * 112
    )

    print(
        "Finished."
    )

    print(
        "\nCSV files:"
    )

    print(
        " ",
        detailed_csv,
    )

    print(
        " ",
        summary_csv,
    )

    print(
        "\nRecovered-image panel:"
    )

    for path in recovered_paths:
        print(
            " ",
            path,
        )

    print(
        "\nAttacked-cipher panel:"
    )

    for path in cipher_paths:
        print(
            " ",
            path,
        )

    print(
        "\nMetric curves:"
    )

    for path in metric_paths:
        print(
            " ",
            path,
        )

    print(
        "\nOutput directory:"
    )

    print(
        " ",
        OUTPUT_DIR,
    )

    print(
        "=" * 112
    )


if __name__ == "__main__":
    main()
