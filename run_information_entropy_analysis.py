# -*- coding: utf-8 -*-
"""
Information-entropy analysis for four grayscale images.

Test images:
    Cameraman
    Peppers
    Boat
    Baboon

Protocol:
    1. Read each image as a 512×512 grayscale image.
    2. Encrypt it with fdcs_dh_ref512.py at CR=0.90.
    3. Convert the complex hologram into an 8-bit phase cipher image.
    4. Calculate Shannon information entropy for both plaintext and cipher images.
    5. Save detailed results, average results, cipher images, and paper-style figures.

Outputs:
    results_information_entropy/
        information_entropy_results.csv
        information_entropy_summary.csv
        information_entropy_bar_chart.png/.tiff/.pdf
        information_entropy_table.png/.tiff/.pdf
        plaintext_cipher_panel.png/.tiff/.pdf
        cipher_phase_images/
            Cameraman_cipher_phase.png
            Peppers_cipher_phase.png
            Boat_cipher_phase.png
            Baboon_cipher_phase.png

Run:
    python run_information_entropy_analysis.py
"""

import csv
from pathlib import Path
from typing import List, Tuple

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

CR = 0.90
X0 = 0.123456
R = 3.99
SEED = 1234

OUT_DIR = Path(
    r"E:\Pythonxm\xuanzejiami\results_information_entropy"
)

IDEAL_ENTROPY = 8.0


# =========================================================
# 2. Basic image helpers
# =========================================================

def read_gray_512_u8(path: str) -> np.ndarray:
    """
    Read an image as 512×512 grayscale uint8.
    """
    image = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise FileNotFoundError(
            f"Image not found or unreadable: {path}"
        )

    image = cv2.resize(
        image,
        (512, 512),
        interpolation=cv2.INTER_AREA,
    )

    return image.astype(np.uint8)


def phase_cipher_uint8(
    complex_hologram: np.ndarray,
) -> np.ndarray:
    """
    Convert complex hologram phase from [-pi, pi] to uint8 [0,255].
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


def save_gray_u8(
    path: Path,
    image_u8: np.ndarray,
) -> None:
    """
    Save an 8-bit grayscale image.
    """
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


# =========================================================
# 3. Shannon information entropy
# =========================================================

def information_entropy_u8(
    image_u8: np.ndarray,
) -> float:
    """
    Calculate Shannon information entropy for an 8-bit grayscale image.

    H = -sum(p_i * log2(p_i)), i = 0,...,255
    """
    image_u8 = np.asarray(
        image_u8,
        dtype=np.uint8,
    )

    histogram = np.bincount(
        image_u8.reshape(-1),
        minlength=256,
    ).astype(np.float64)

    probability = (
        histogram
        / histogram.sum()
    )

    probability = probability[
        probability > 0
    ]

    entropy = -np.sum(
        probability
        * np.log2(probability)
    )

    return float(entropy)


def normalized_entropy(
    entropy_value: float,
) -> float:
    """
    Normalize entropy by the 8-bit maximum value.
    """
    return float(
        entropy_value / IDEAL_ENTROPY
    )


# =========================================================
# 4. Run one image
# =========================================================

def run_one_image(
    image_name: str,
    image_path: str,
    index: int,
):
    """
    Calculate plaintext and ciphertext entropy for one test image.
    """
    print(
        f"\nProcessing: {image_name}"
    )
    print(
        f"Input path: {image_path}"
    )

    plaintext_u8 = read_gray_512_u8(
        image_path
    )

    plaintext01 = (
        plaintext_u8.astype(np.float64)
        / 255.0
    )

    hologram, phi, key = base.encrypt(
        plaintext01,
        cr=CR,
        x0=X0,
        r=R,
        seed=SEED + index,
    )

    cipher_phase_u8 = phase_cipher_uint8(
        hologram
    )

    plaintext_entropy = information_entropy_u8(
        plaintext_u8
    )

    cipher_entropy = information_entropy_u8(
        cipher_phase_u8
    )

    entropy_increase = (
        cipher_entropy - plaintext_entropy
    )

    deviation_from_ideal = (
        IDEAL_ENTROPY - cipher_entropy
    )

    normalized_cipher_entropy = normalized_entropy(
        cipher_entropy
    )

    cipher_dir = (
        OUT_DIR / "cipher_phase_images"
    )

    cipher_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_gray_u8(
        cipher_dir
        / f"{image_name}_cipher_phase.png",
        cipher_phase_u8,
    )

    print(
        f"Plain entropy={plaintext_entropy:.6f} | "
        f"Cipher entropy={cipher_entropy:.6f} | "
        f"Deviation from 8={deviation_from_ideal:.6f} | "
        f"Normalized={normalized_cipher_entropy:.6f}"
    )

    result_row = {
        "image": image_name,
        "image_path": image_path,
        "compression_ratio": CR,
        "plaintext_height": int(
            plaintext_u8.shape[0]
        ),
        "plaintext_width": int(
            plaintext_u8.shape[1]
        ),
        "cipher_height": int(
            cipher_phase_u8.shape[0]
        ),
        "cipher_width": int(
            cipher_phase_u8.shape[1]
        ),
        "plaintext_entropy": plaintext_entropy,
        "cipher_entropy": cipher_entropy,
        "entropy_increase": entropy_increase,
        "ideal_entropy": IDEAL_ENTROPY,
        "deviation_from_ideal": deviation_from_ideal,
        "normalized_cipher_entropy": normalized_cipher_entropy,
    }

    visualization = {
        "image_name": image_name,
        "plaintext_u8": plaintext_u8,
        "cipher_phase_u8": cipher_phase_u8,
        "plaintext_entropy": plaintext_entropy,
        "cipher_entropy": cipher_entropy,
    }

    return result_row, visualization


# =========================================================
# 5. CSV saving
# =========================================================

def save_detailed_csv(
    result_rows: List[dict],
) -> Path:
    csv_path = (
        OUT_DIR
        / "information_entropy_results.csv"
    )

    fieldnames = [
        "image",
        "image_path",
        "compression_ratio",
        "plaintext_height",
        "plaintext_width",
        "cipher_height",
        "cipher_width",
        "plaintext_entropy",
        "cipher_entropy",
        "entropy_increase",
        "ideal_entropy",
        "deviation_from_ideal",
        "normalized_cipher_entropy",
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
        OUT_DIR
        / "information_entropy_summary.csv"
    )

    plaintext_values = np.array(
        [
            row["plaintext_entropy"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    cipher_values = np.array(
        [
            row["cipher_entropy"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    deviation_values = np.array(
        [
            row["deviation_from_ideal"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    summary_rows = [
        {
            "data_type": "Plaintext",
            "mean_entropy": float(
                np.mean(plaintext_values)
            ),
            "std_entropy": float(
                np.std(plaintext_values, ddof=0)
            ),
            "minimum_entropy": float(
                np.min(plaintext_values)
            ),
            "maximum_entropy": float(
                np.max(plaintext_values)
            ),
            "ideal_entropy": IDEAL_ENTROPY,
            "mean_deviation_from_ideal": float(
                IDEAL_ENTROPY
                - np.mean(plaintext_values)
            ),
        },
        {
            "data_type": "Cipher phase",
            "mean_entropy": float(
                np.mean(cipher_values)
            ),
            "std_entropy": float(
                np.std(cipher_values, ddof=0)
            ),
            "minimum_entropy": float(
                np.min(cipher_values)
            ),
            "maximum_entropy": float(
                np.max(cipher_values)
            ),
            "ideal_entropy": IDEAL_ENTROPY,
            "mean_deviation_from_ideal": float(
                np.mean(deviation_values)
            ),
        },
    ]

    fieldnames = [
        "data_type",
        "mean_entropy",
        "std_entropy",
        "minimum_entropy",
        "maximum_entropy",
        "ideal_entropy",
        "mean_deviation_from_ideal",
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
        OUT_DIR / f"{filename_stem}.png"
    )

    tiff_path = (
        OUT_DIR / f"{filename_stem}.tiff"
    )

    pdf_path = (
        OUT_DIR / f"{filename_stem}.pdf"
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
    # compatibility with Windows image viewers.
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
# 7. Entropy bar chart
# =========================================================

def create_entropy_bar_chart(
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

    image_names = [
        row["image"]
        for row in result_rows
    ]

    plaintext_values = np.array(
        [
            row["plaintext_entropy"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    cipher_values = np.array(
        [
            row["cipher_entropy"]
            for row in result_rows
        ],
        dtype=np.float64,
    )

    x = np.arange(
        len(image_names),
        dtype=np.float64,
    )

    width = 0.34

    figure, axis = plt.subplots(
        figsize=(9.6, 5.6),
        dpi=300,
    )

    bars_plain = axis.bar(
        x - width / 2,
        plaintext_values,
        width=width,
        label="Plaintext",
        edgecolor="black",
        linewidth=0.8,
    )

    bars_cipher = axis.bar(
        x + width / 2,
        cipher_values,
        width=width,
        label="Cipher phase",
        edgecolor="black",
        linewidth=0.8,
        hatch="//",
    )

    axis.axhline(
        IDEAL_ENTROPY,
        linestyle="--",
        linewidth=1.4,
        label="Ideal value (8.0)",
    )

    axis.set_xlabel(
        "Test image",
        fontsize=14,
    )

    axis.set_ylabel(
        "Information entropy (bit)",
        fontsize=14,
    )

    axis.set_xticks(x)

    axis.set_xticklabels(
        image_names,
        fontsize=12,
    )

    axis.set_ylim(
        0,
        8.25,
    )

    axis.set_yticks(
        np.arange(
            0,
            8.5,
            1.0,
        )
    )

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
        spine.set_linewidth(1.0)

    axis.legend(
        loc="lower right",
        fontsize=10.5,
        frameon=True,
        fancybox=False,
        edgecolor="black",
    )

    # Plaintext values
    for bar, value in zip(
        bars_plain,
        plaintext_values,
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.055,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            rotation=90,
        )

    # Cipher values
    for bar, value in zip(
        bars_cipher,
        cipher_values,
    ):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.055,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            rotation=90,
        )

    plt.subplots_adjust(
        left=0.10,
        right=0.985,
        top=0.97,
        bottom=0.14,
    )

    return save_figure(
        figure,
        "information_entropy_bar_chart",
    )


# =========================================================
# 8. Plaintext/cipher panel
# =========================================================

def create_plain_cipher_panel(
    visualization_rows: List[dict],
) -> Tuple[Path, Path, Path]:
    """
    Create a 4×2 panel:
        left: plaintext
        right: cipher phase image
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
        nrows=len(visualization_rows),
        ncols=2,
        figsize=(7.5, 12.5),
        dpi=300,
        squeeze=False,
    )

    column_titles = [
        "Plaintext image",
        "Cipher phase image",
    ]

    for row_index, data in enumerate(
        visualization_rows
    ):
        display_images = [
            data["plaintext_u8"],
            data["cipher_phase_u8"],
        ]

        display_entropy = [
            data["plaintext_entropy"],
            data["cipher_entropy"],
        ]

        for column_index in range(2):
            axis = axes[
                row_index,
                column_index,
            ]

            axis.imshow(
                display_images[
                    column_index
                ],
                cmap="gray",
                vmin=0,
                vmax=255,
            )

            axis.axis("off")

            if row_index == 0:
                axis.set_title(
                    column_titles[
                        column_index
                    ],
                    fontsize=14,
                    pad=8,
                )

            axis.text(
                0.5,
                -0.055,
                (
                    f"H={display_entropy[column_index]:.6f}"
                ),
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=11,
            )

            if column_index == 0:
                axis.text(
                    -0.08,
                    0.5,
                    data["image_name"],
                    transform=axis.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=13,
                )

    plt.subplots_adjust(
        left=0.09,
        right=0.985,
        top=0.965,
        bottom=0.04,
        wspace=0.05,
        hspace=0.16,
    )

    return save_figure(
        figure,
        "plaintext_cipher_panel",
    )


# =========================================================
# 9. Numerical table figure
# =========================================================

def create_entropy_table(
    result_rows: List[dict],
) -> Tuple[Path, Path, Path]:
    plt.rcParams["font.family"] = (
        "Times New Roman"
    )

    plt.rcParams["axes.unicode_minus"] = (
        False
    )

    table_rows = []

    for row in result_rows:
        table_rows.append(
            [
                row["image"],
                f"{row['plaintext_entropy']:.6f}",
                f"{row['cipher_entropy']:.6f}",
                f"{row['deviation_from_ideal']:.6f}",
            ]
        )

    mean_plain = float(
        np.mean(
            [
                row["plaintext_entropy"]
                for row in result_rows
            ]
        )
    )

    mean_cipher = float(
        np.mean(
            [
                row["cipher_entropy"]
                for row in result_rows
            ]
        )
    )

    mean_deviation = float(
        np.mean(
            [
                row["deviation_from_ideal"]
                for row in result_rows
            ]
        )
    )

    table_rows.append(
        [
            "Average",
            f"{mean_plain:.6f}",
            f"{mean_cipher:.6f}",
            f"{mean_deviation:.6f}",
        ]
    )

    column_labels = [
        "Image",
        "Plaintext entropy",
        "Cipher entropy",
        "Deviation from 8",
    ]

    figure, axis = plt.subplots(
        figsize=(9.2, 3.2),
        dpi=300,
    )

    axis.axis("off")

    table = axis.table(
        cellText=table_rows,
        colLabels=column_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[
            0.20,
            0.25,
            0.25,
            0.25,
        ],
    )

    table.auto_set_font_size(
        False
    )

    table.set_fontsize(
        11
    )

    table.scale(
        1.0,
        1.6,
    )

    # Emphasize header and average row.
    number_of_rows = len(
        table_rows
    )

    for (
        row_index,
        column_index,
    ), cell in table.get_celld().items():
        cell.set_edgecolor(
            "black"
        )

        cell.set_linewidth(
            0.7
        )

        if row_index == 0:
            cell.set_text_props(
                weight="bold"
            )

        if row_index == number_of_rows:
            cell.set_text_props(
                weight="bold"
            )

    plt.subplots_adjust(
        left=0.02,
        right=0.98,
        top=0.98,
        bottom=0.02,
    )

    return save_figure(
        figure,
        "information_entropy_table",
    )


# =========================================================
# 10. Console table
# =========================================================

def print_console_table(
    result_rows: List[dict],
) -> None:
    print(
        "\n"
        + "=" * 92
    )

    print(
        f"{'Image':12s} | "
        f"{'Plain entropy':>14s} | "
        f"{'Cipher entropy':>14s} | "
        f"{'Deviation from 8':>17s}"
    )

    print(
        "-" * 92
    )

    for row in result_rows:
        print(
            f"{row['image']:12s} | "
            f"{row['plaintext_entropy']:14.6f} | "
            f"{row['cipher_entropy']:14.6f} | "
            f"{row['deviation_from_ideal']:17.6f}"
        )

    mean_plain = np.mean(
        [
            row["plaintext_entropy"]
            for row in result_rows
        ]
    )

    mean_cipher = np.mean(
        [
            row["cipher_entropy"]
            for row in result_rows
        ]
    )

    mean_deviation = np.mean(
        [
            row["deviation_from_ideal"]
            for row in result_rows
        ]
    )

    print(
        "-" * 92
    )

    print(
        f"{'Average':12s} | "
        f"{mean_plain:14.6f} | "
        f"{mean_cipher:14.6f} | "
        f"{mean_deviation:17.6f}"
    )

    print(
        "=" * 92
    )


# =========================================================
# 11. Main
# =========================================================

def main() -> None:
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_rows: List[dict] = []
    visualization_rows: List[dict] = []

    print(
        "=" * 92
    )

    print(
        "Information-entropy analysis for "
        "Cameraman, Peppers, Boat and Baboon"
    )

    print(
        f"Compression ratio: CR={CR:.2f}"
    )

    print(
        "=" * 92
    )

    for index, (
        image_name,
        image_path,
    ) in enumerate(IMAGE_LIST):
        if not Path(image_path).exists():
            print(
                f"\n[ERROR] Image not found: "
                f"{image_path}"
            )
            continue

        try:
            result_row, visualization = (
                run_one_image(
                    image_name,
                    image_path,
                    index,
                )
            )

            result_rows.append(
                result_row
            )

            visualization_rows.append(
                visualization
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

    detailed_csv = save_detailed_csv(
        result_rows
    )

    summary_csv = save_summary_csv(
        result_rows
    )

    print_console_table(
        result_rows
    )

    print(
        "\nCreating entropy bar chart..."
    )

    bar_paths = create_entropy_bar_chart(
        result_rows
    )

    plt.close("all")

    print(
        "Creating plaintext/cipher panel..."
    )

    panel_paths = create_plain_cipher_panel(
        visualization_rows
    )

    plt.close("all")

    print(
        "Creating numerical entropy table..."
    )

    table_paths = create_entropy_table(
        result_rows
    )

    plt.close("all")

    print(
        "\nSaved CSV files:"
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
        "\nSaved bar chart:"
    )

    for path in bar_paths:
        print(
            " ",
            path,
        )

    print(
        "\nSaved image panel:"
    )

    for path in panel_paths:
        print(
            " ",
            path,
        )

    print(
        "\nSaved table figure:"
    )

    for path in table_paths:
        print(
            " ",
            path,
        )

    print(
        "\nOutput directory:"
    )

    print(
        " ",
        OUT_DIR,
    )

    print(
        "\nFinished."
    )


if __name__ == "__main__":
    main()
