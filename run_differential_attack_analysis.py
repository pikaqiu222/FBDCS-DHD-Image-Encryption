# -*- coding: utf-8 -*-
"""
Differential attack analysis for four grayscale images.

Images:
    Cameraman
    Peppers
    Boat
    Baboon

Experimental protocol:
    1. Encrypt the original plaintext image.
    2. Change one plaintext pixel by one gray level.
    3. Encrypt the modified image using exactly the same secret key,
       random seed, compression ratio, and algorithm parameters.
    4. Calculate NPCR and UACI between the two cipher phase images.

Outputs:
    results_differential_attack/
        differential_attack_results.csv
        differential_attack_summary.csv
        differential_attack_visual_panel.png
        differential_attack_visual_panel.tiff
        differential_attack_visual_panel.pdf
        npcr_uaci_bar_chart.png
        npcr_uaci_bar_chart.tiff
        npcr_uaci_bar_chart.pdf

Run:
    python run_differential_attack_analysis.py
"""

import csv
import time
from pathlib import Path

import cv2
import matplotlib

# 防止在无图形界面环境下报错
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

import fdcs_dh_ref512 as base


# =========================================================
# 1. Experimental settings
# =========================================================

IMAGE_LIST = [
    (
        "Cameraman",
        r"E:\Dataset\cameraman.tif",
    ),
    (
        "Peppers",
        r"E:\Dataset\Peppers.tiff",
    ),
    (
        "Boat",
        r"E:\Dataset\boat.512.tiff",
    ),
    (
        "Baboon",
        r"E:\Dataset\Baboon.tiff",
    ),
]

CR = 0.90

X0 = 0.123456
R = 3.99
SEED = 1234

OUTPUT_DIR = Path(
    r"E:\Pythonxm\xuanzejiami\results_differential_attack"
)

# 8-bit 随机密文下的理论参考值
IDEAL_NPCR = 99.609375
IDEAL_UACI = 33.4635417


# =========================================================
# 2. Basic functions
# =========================================================

def float01_to_uint8(
    image01: np.ndarray,
) -> np.ndarray:
    """
    Convert an image in [0,1] to uint8 [0,255].
    """
    return np.clip(
        np.rint(image01 * 255.0),
        0,
        255,
    ).astype(np.uint8)


def uint8_to_float01(
    image_u8: np.ndarray,
) -> np.ndarray:
    """
    Convert uint8 [0,255] to float64 [0,1].
    """
    return (
        image_u8.astype(np.float64)
        / 255.0
    )


def phase_cipher_uint8(
    complex_hologram: np.ndarray,
) -> np.ndarray:
    """
    Convert a complex hologram into an 8-bit phase cipher image.

    The phase range [-pi, pi] is linearly mapped to [0,255].
    """
    phase = np.angle(
        complex_hologram
    )

    phase01 = (
        phase + np.pi
    ) / (
        2.0 * np.pi
    )

    return np.clip(
        np.rint(phase01 * 255.0),
        0,
        255,
    ).astype(np.uint8)


def modify_one_plaintext_pixel(
    image01: np.ndarray,
):
    """
    Change the center pixel by exactly one gray level.

    When the center pixel is 255, it is decreased to 254.
    Otherwise, it is increased by one gray level.
    """
    image_u8 = float01_to_uint8(
        image01
    )

    modified_u8 = image_u8.copy()

    height, width = modified_u8.shape

    row = height // 2
    column = width // 2

    original_value = int(
        modified_u8[row, column]
    )

    if original_value < 255:
        modified_value = original_value + 1
    else:
        modified_value = original_value - 1

    modified_u8[
        row,
        column,
    ] = np.uint8(
        modified_value
    )

    modified01 = uint8_to_float01(
        modified_u8
    )

    pixel_information = {
        "row": row,
        "column": column,
        "original_value": original_value,
        "modified_value": modified_value,
        "gray_level_change": (
            modified_value
            - original_value
        ),
    }

    return modified01, modified_u8, pixel_information


def calculate_npcr_uaci(
    cipher1_u8: np.ndarray,
    cipher2_u8: np.ndarray,
):
    """
    Calculate NPCR and UACI.

    NPCR:
        Percentage of pixels whose values differ between two ciphertexts.

    UACI:
        Average normalized intensity difference between two ciphertexts.
    """
    if cipher1_u8.shape != cipher2_u8.shape:
        raise ValueError(
            "Cipher images must have the same shape."
        )

    cipher1 = cipher1_u8.astype(
        np.int16
    )

    cipher2 = cipher2_u8.astype(
        np.int16
    )

    changed_pixels = (
        cipher1 != cipher2
    )

    npcr = (
        np.sum(changed_pixels)
        / changed_pixels.size
        * 100.0
    )

    uaci = (
        np.mean(
            np.abs(
                cipher1 - cipher2
            ) / 255.0
        )
        * 100.0
    )

    changed_pixel_count = int(
        np.sum(changed_pixels)
    )

    total_pixel_count = int(
        changed_pixels.size
    )

    return (
        float(npcr),
        float(uaci),
        changed_pixel_count,
        total_pixel_count,
    )


def save_gray_u8(
    output_path: Path,
    image_u8: np.ndarray,
) -> None:
    """
    Save an 8-bit grayscale image.
    """
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    success = cv2.imwrite(
        str(output_path),
        image_u8,
    )

    if not success:
        raise RuntimeError(
            f"Failed to save image: {output_path}"
        )


def save_gray_float01(
    output_path: Path,
    image01: np.ndarray,
) -> None:
    """
    Save a grayscale image in [0,1].
    """
    save_gray_u8(
        output_path,
        float01_to_uint8(image01),
    )


# =========================================================
# 3. Run one differential attack experiment
# =========================================================

def run_one_image(
    image_name: str,
    image_path: str,
):
    """
    Run differential attack analysis for one image.
    """
    print(
        f"\nProcessing: {image_name}"
    )

    print(
        f"Input path: {image_path}"
    )

    start_time = time.perf_counter()

    # -----------------------------------------------------
    # Read plaintext
    # -----------------------------------------------------

    plaintext = base.read_gray_512(
        image_path
    )

    plaintext_u8 = float01_to_uint8(
        plaintext
    )

    # -----------------------------------------------------
    # Modify one pixel by one gray level
    # -----------------------------------------------------

    (
        modified_plaintext,
        modified_plaintext_u8,
        pixel_information,
    ) = modify_one_plaintext_pixel(
        plaintext
    )

    # -----------------------------------------------------
    # Encrypt original plaintext
    # -----------------------------------------------------

    hologram1, phi1, key1 = base.encrypt(
        plaintext,
        cr=CR,
        x0=X0,
        r=R,
        seed=SEED,
    )

    cipher1_u8 = phase_cipher_uint8(
        hologram1
    )

    # -----------------------------------------------------
    # Encrypt modified plaintext
    #
    # The key, seed and all parameters remain unchanged.
    # Therefore, ciphertext differences are caused only
    # by the one-pixel plaintext modification.
    # -----------------------------------------------------

    hologram2, phi2, key2 = base.encrypt(
        modified_plaintext,
        cr=CR,
        x0=X0,
        r=R,
        seed=SEED,
    )

    cipher2_u8 = phase_cipher_uint8(
        hologram2
    )

    # -----------------------------------------------------
    # Differential maps
    # -----------------------------------------------------

    binary_difference = (
        cipher1_u8 != cipher2_u8
    ).astype(np.uint8) * 255

    absolute_difference = cv2.absdiff(
        cipher1_u8,
        cipher2_u8,
    )

    # -----------------------------------------------------
    # Calculate NPCR and UACI
    # -----------------------------------------------------

    (
        npcr_value,
        uaci_value,
        changed_pixel_count,
        total_pixel_count,
    ) = calculate_npcr_uaci(
        cipher1_u8,
        cipher2_u8,
    )

    elapsed_time = (
        time.perf_counter()
        - start_time
    )

    # -----------------------------------------------------
    # Save individual results
    # -----------------------------------------------------

    image_output_dir = (
        OUTPUT_DIR
        / image_name.lower()
    )

    image_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_gray_u8(
        image_output_dir
        / f"{image_name.lower()}_plaintext.png",
        plaintext_u8,
    )

    save_gray_u8(
        image_output_dir
        / f"{image_name.lower()}_modified_plaintext.png",
        modified_plaintext_u8,
    )

    save_gray_u8(
        image_output_dir
        / f"{image_name.lower()}_cipher1.png",
        cipher1_u8,
    )

    save_gray_u8(
        image_output_dir
        / f"{image_name.lower()}_cipher2.png",
        cipher2_u8,
    )

    save_gray_u8(
        image_output_dir
        / f"{image_name.lower()}_binary_difference.png",
        binary_difference,
    )

    save_gray_u8(
        image_output_dir
        / f"{image_name.lower()}_absolute_difference.png",
        absolute_difference,
    )

    # 保存完整复全息密文，便于后续检查
    np.save(
        str(
            image_output_dir
            / f"{image_name.lower()}_hologram1.npy"
        ),
        hologram1,
    )

    np.save(
        str(
            image_output_dir
            / f"{image_name.lower()}_hologram2.npy"
        ),
        hologram2,
    )

    print(
        f"Pixel position=({pixel_information['row']}, "
        f"{pixel_information['column']}) | "
        f"{pixel_information['original_value']} -> "
        f"{pixel_information['modified_value']}"
    )

    print(
        f"NPCR={npcr_value:.6f}% | "
        f"UACI={uaci_value:.6f}% | "
        f"Changed pixels={changed_pixel_count}/"
        f"{total_pixel_count} | "
        f"Time={elapsed_time:.3f}s"
    )

    result_row = {
        "image": image_name,
        "image_path": image_path,
        "cr": CR,
        "modified_row": pixel_information["row"],
        "modified_column": pixel_information["column"],
        "original_pixel_value": (
            pixel_information["original_value"]
        ),
        "modified_pixel_value": (
            pixel_information["modified_value"]
        ),
        "gray_level_change": (
            pixel_information["gray_level_change"]
        ),
        "changed_cipher_pixels": changed_pixel_count,
        "total_cipher_pixels": total_pixel_count,
        "npcr_percent": npcr_value,
        "uaci_percent": uaci_value,
        "ideal_npcr_percent": IDEAL_NPCR,
        "ideal_uaci_percent": IDEAL_UACI,
        "npcr_deviation": (
            npcr_value - IDEAL_NPCR
        ),
        "uaci_deviation": (
            uaci_value - IDEAL_UACI
        ),
        "time_sec": elapsed_time,
        "output_dir": str(
            image_output_dir
        ),
    }

    visualization_data = {
        "image_name": image_name,
        "plaintext_u8": plaintext_u8,
        "modified_plaintext_u8": modified_plaintext_u8,
        "cipher1_u8": cipher1_u8,
        "cipher2_u8": cipher2_u8,
        "absolute_difference_u8": absolute_difference,
        "binary_difference_u8": binary_difference,
        "npcr": npcr_value,
        "uaci": uaci_value,
    }

    return result_row, visualization_data


# =========================================================
# 4. Save CSV files
# =========================================================

def save_results_csv(
    result_rows: list,
) -> Path:
    """
    Save the detailed differential attack results.
    """
    csv_path = (
        OUTPUT_DIR
        / "differential_attack_results.csv"
    )

    fieldnames = [
        "image",
        "image_path",
        "cr",
        "modified_row",
        "modified_column",
        "original_pixel_value",
        "modified_pixel_value",
        "gray_level_change",
        "changed_cipher_pixels",
        "total_cipher_pixels",
        "npcr_percent",
        "uaci_percent",
        "ideal_npcr_percent",
        "ideal_uaci_percent",
        "npcr_deviation",
        "uaci_deviation",
        "time_sec",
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
    result_rows: list,
) -> Path:
    """
    Save average NPCR and UACI.
    """
    npcr_values = np.array(
        [
            row["npcr_percent"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    uaci_values = np.array(
        [
            row["uaci_percent"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    summary_path = (
        OUTPUT_DIR
        / "differential_attack_summary.csv"
    )

    summary_rows = [
        {
            "metric": "NPCR",
            "mean_percent": float(
                np.mean(npcr_values)
            ),
            "std_percent": float(
                np.std(npcr_values, ddof=0)
            ),
            "minimum_percent": float(
                np.min(npcr_values)
            ),
            "maximum_percent": float(
                np.max(npcr_values)
            ),
            "ideal_reference_percent": IDEAL_NPCR,
        },
        {
            "metric": "UACI",
            "mean_percent": float(
                np.mean(uaci_values)
            ),
            "std_percent": float(
                np.std(uaci_values, ddof=0)
            ),
            "minimum_percent": float(
                np.min(uaci_values)
            ),
            "maximum_percent": float(
                np.max(uaci_values)
            ),
            "ideal_reference_percent": IDEAL_UACI,
        },
    ]

    fieldnames = [
        "metric",
        "mean_percent",
        "std_percent",
        "minimum_percent",
        "maximum_percent",
        "ideal_reference_percent",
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
# 5. Compatible figure saving
# =========================================================

def save_figure(
    figure,
    file_stem: str,
):
    """
    Save PNG, TIFF and PDF.

    The PNG is rewritten by OpenCV to avoid RGBA compatibility
    problems in some Windows image viewers.
    """
    png_path = (
        OUTPUT_DIR
        / f"{file_stem}.png"
    )

    tiff_path = (
        OUTPUT_DIR
        / f"{file_stem}.tiff"
    )

    pdf_path = (
        OUTPUT_DIR
        / f"{file_stem}.pdf"
    )

    figure.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
        transparent=False,
    )

    figure.savefig(
        tiff_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
        transparent=False,
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.04,
        facecolor="white",
        transparent=False,
    )

    # 强制将 PNG 转换为普通三通道 RGB/BGR PNG
    compatible_png = cv2.imread(
        str(png_path),
        cv2.IMREAD_COLOR,
    )

    if compatible_png is not None:
        cv2.imwrite(
            str(png_path),
            compatible_png,
        )

    return (
        png_path,
        tiff_path,
        pdf_path,
    )


# =========================================================
# 6. Differential visualization panel
# =========================================================

def create_visual_panel(
    visualization_rows: list,
):
    """
    Create a 4×5 visualization panel.

    Columns:
        (a) Plaintext image
        (b) Modified plaintext image
        (c) Cipher image C1
        (d) Cipher image C2
        (e) Absolute difference image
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
        nrows=4,
        ncols=5,
        figsize=(14.5, 11.2),
        dpi=300,
    )

    column_titles = [
        "Plaintext image",
        "Modified plaintext",
        "Cipher image $C_1$",
        "Cipher image $C_2$",
        "Absolute difference",
    ]

    panel_labels = [
        "(a)",
        "(b)",
        "(c)",
        "(d)",
        "(e)",
    ]

    for row_index, data in enumerate(
        visualization_rows
    ):
        display_images = [
            data["plaintext_u8"],
            data["modified_plaintext_u8"],
            data["cipher1_u8"],
            data["cipher2_u8"],
            data["absolute_difference_u8"],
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
                vmin=0,
                vmax=255,
            )

            axis.axis("off")

            if row_index == 0:
                axis.set_title(
                    column_titles[column_index],
                    fontsize=13,
                    pad=8,
                )

            if column_index == 0:
                axis.text(
                    -0.06,
                    0.5,
                    data["image_name"],
                    transform=axis.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=13,
                )

        # 在差分图上标注 NPCR 和 UACI
        axes[
            row_index,
            4,
        ].text(
            0.5,
            -0.08,
            (
                f"NPCR={data['npcr']:.4f}%, "
                f"UACI={data['uaci']:.4f}%"
            ),
            transform=axes[
                row_index,
                4,
            ].transAxes,
            ha="center",
            va="top",
            fontsize=10,
        )

    plt.subplots_adjust(
        left=0.055,
        right=0.99,
        top=0.95,
        bottom=0.075,
        wspace=0.035,
        hspace=0.16,
    )

    figure.canvas.draw()

    # 在最后一排下方添加 (a)-(e)
    for column_index, label in enumerate(
        panel_labels
    ):
        axis_position = axes[
            -1,
            column_index,
        ].get_position()

        center_x = (
            axis_position.x0
            + axis_position.x1
        ) / 2.0

        figure.text(
            center_x,
            0.025,
            label,
            ha="center",
            va="center",
            fontsize=18,
        )

    output_paths = save_figure(
        figure,
        "differential_attack_visual_panel",
    )

    plt.close(
        figure
    )

    return output_paths


# =========================================================
# 7. NPCR and UACI bar chart
# =========================================================

def create_metric_bar_chart(
    result_rows: list,
):
    """
    Create NPCR and UACI bar charts with theoretical references.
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

    image_names = [
        row["image"]
        for row in result_rows
    ]

    npcr_values = np.array(
        [
            row["npcr_percent"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    uaci_values = np.array(
        [
            row["uaci_percent"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    x_positions = np.arange(
        len(image_names)
    )

    figure, axes = plt.subplots(
        1,
        2,
        figsize=(12.5, 4.9),
        dpi=300,
    )

    npcr_axis, uaci_axis = axes

    # -----------------------------------------------------
    # NPCR
    # -----------------------------------------------------

    npcr_axis.bar(
        x_positions,
        npcr_values,
        width=0.58,
        edgecolor="black",
        linewidth=0.8,
    )

    npcr_axis.axhline(
        IDEAL_NPCR,
        linestyle="--",
        linewidth=1.3,
        label=(
            f"Theoretical reference "
            f"({IDEAL_NPCR:.4f}%)"
        ),
    )

    npcr_min = min(
        float(np.min(npcr_values)),
        IDEAL_NPCR,
    )

    npcr_max = max(
        float(np.max(npcr_values)),
        IDEAL_NPCR,
    )

    npcr_margin = max(
        (npcr_max - npcr_min) * 1.8,
        0.035,
    )

    npcr_axis.set_ylim(
        npcr_min - npcr_margin,
        npcr_max + npcr_margin,
    )

    npcr_axis.set_ylabel(
        "NPCR (%)",
        fontsize=13,
    )

    npcr_axis.set_xticks(
        x_positions
    )

    npcr_axis.set_xticklabels(
        image_names,
        fontsize=11,
    )

    npcr_axis.legend(
        loc="best",
        fontsize=9,
        frameon=True,
        fancybox=False,
        edgecolor="black",
    )

    # -----------------------------------------------------
    # UACI
    # -----------------------------------------------------

    uaci_axis.bar(
        x_positions,
        uaci_values,
        width=0.58,
        edgecolor="black",
        linewidth=0.8,
    )

    uaci_axis.axhline(
        IDEAL_UACI,
        linestyle="--",
        linewidth=1.3,
        label=(
            f"Theoretical reference "
            f"({IDEAL_UACI:.4f}%)"
        ),
    )

    uaci_min = min(
        float(np.min(uaci_values)),
        IDEAL_UACI,
    )

    uaci_max = max(
        float(np.max(uaci_values)),
        IDEAL_UACI,
    )

    uaci_margin = max(
        (uaci_max - uaci_min) * 0.35,
        0.08,
    )

    uaci_axis.set_ylim(
        uaci_min - uaci_margin,
        uaci_max + uaci_margin,
    )

    uaci_axis.set_ylabel(
        "UACI (%)",
        fontsize=13,
    )

    uaci_axis.set_xticks(
        x_positions
    )

    uaci_axis.set_xticklabels(
        image_names,
        fontsize=11,
    )

    uaci_axis.legend(
        loc="best",
        fontsize=9,
        frameon=True,
        fancybox=False,
        edgecolor="black",
    )

    # -----------------------------------------------------
    # Common styles and value labels
    # -----------------------------------------------------

    for axis, values in zip(
        axes,
        [npcr_values, uaci_values],
    ):
        axis.grid(
            axis="y",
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

        for spine in axis.spines.values():
            spine.set_linewidth(
                1.0
            )

        y_lower, y_upper = axis.get_ylim()

        label_offset = (
            y_upper - y_lower
        ) * 0.018

        for x_position, value in zip(
            x_positions,
            values,
        ):
            axis.text(
                x_position,
                value + label_offset,
                f"{value:.4f}",
                ha="center",
                va="bottom",
                fontsize=9,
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
        wspace=0.20,
    )

    output_paths = save_figure(
        figure,
        "npcr_uaci_bar_chart",
    )

    plt.close(
        figure
    )

    return output_paths


# =========================================================
# 8. Main
# =========================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_rows = []
    visualization_rows = []

    print("=" * 100)
    print(
        "Differential attack analysis for "
        "Cameraman, Peppers, Boat and Baboon"
    )
    print("=" * 100)

    for image_name, image_path in IMAGE_LIST:
        if not Path(image_path).exists():
            print(
                f"\n[ERROR] Image not found: "
                f"{image_path}"
            )
            continue

        try:
            result_row, visualization_data = (
                run_one_image(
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
                f"\n[FAILED] {image_name}: "
                f"{exception}"
            )

    if not result_rows:
        raise RuntimeError(
            "No image was successfully processed."
        )

    results_csv = save_results_csv(
        result_rows
    )

    summary_csv = save_summary_csv(
        result_rows
    )

    print("\nCreating visualization panel...")

    visual_paths = create_visual_panel(
        visualization_rows
    )

    print("Creating NPCR/UACI bar chart...")

    metric_paths = create_metric_bar_chart(
        result_rows
    )

    npcr_mean = np.mean(
        [
            row["npcr_percent"]
            for row in result_rows
        ]
    )

    uaci_mean = np.mean(
        [
            row["uaci_percent"]
            for row in result_rows
        ]
    )

    print("\n" + "=" * 100)
    print("Finished.")
    print(
        f"Average NPCR = "
        f"{npcr_mean:.6f}%"
    )
    print(
        f"Average UACI = "
        f"{uaci_mean:.6f}%"
    )

    print("\nSaved files:")
    print(" ", results_csv)
    print(" ", summary_csv)

    for path in visual_paths:
        print(" ", path)

    for path in metric_paths:
        print(" ", path)

    print("=" * 100)


if __name__ == "__main__":
    main()