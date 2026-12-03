# -*- coding: utf-8 -*-
"""
3D adjacent-pixel correlation scatter analysis with numerical coefficients.

Images:
    Cameraman, Peppers, Boat, Baboon

The Pearson correlation coefficient is calculated from ALL adjacent-pixel
pairs. Random sampling is used only for scatter visualization.

Outputs:
    E:/Pythonxm/xuanzejiami/results_correlation_3d/
        correlation_3d_plain_cipher_with_values.png
        correlation_3d_plain_cipher_with_values.tiff
        correlation_3d_plain_cipher_with_values.pdf
        correlation_coefficients.csv
        correlation_coefficients_wide.csv
        correlation_coefficients_table.png
        correlation_coefficients_table.tiff
        correlation_coefficients_table.pdf
        cipher_phase_images/*.png

Run:
    python run_correlation_scatter_3d_with_values.py
"""

import csv
from pathlib import Path

import cv2
import matplotlib

# Avoid GUI-related errors.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

import fdcs_dh_ref512 as base


# =========================================================
# 1. Experiment settings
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
    r"E:\Pythonxm\xuanzejiami\results_correlation_3d"
)

# Color order: Cameraman, Peppers, Boat, Baboon
COLORS = [
    "#1f3aff",  # blue
    "#ff1f1f",  # red
    "#00c92f",  # green
    "#111111",  # black
]

# Number of adjacent-pixel pairs sampled only for scatter visualization.
POINTS_PER_IMAGE = 6000

# Jitter along the image-category axis to form colored point bands.
Y_JITTER = 0.06

DIRECTIONS = [
    ("horizontal", "Horizontal"),
    ("vertical", "Vertical"),
    ("diagonal", "Diagonal"),
]


# =========================================================
# 2. Image preparation
# =========================================================

def read_gray_512_u8(path: str) -> np.ndarray:
    """
    Read an image using the same preprocessing as the main encryption code.

    Returns:
        512x512 uint8 grayscale image.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Image not found: {path}")

    image01 = base.read_gray_512(path)

    return np.clip(
        np.rint(image01 * 255.0),
        0,
        255,
    ).astype(np.uint8)


def phase_cipher_uint8(hologram: np.ndarray) -> np.ndarray:
    """
    Convert a complex hologram to an 8-bit phase cipher image.
    """
    phase = np.angle(hologram)
    phase01 = (phase + np.pi) / (2.0 * np.pi)

    return np.clip(
        np.rint(phase01 * 255.0),
        0,
        255,
    ).astype(np.uint8)


def prepare_plain_and_cipher_images():
    """
    Prepare four plaintext images and their corresponding cipher phase images.
    """
    plain_images = []
    cipher_images = []

    cipher_dir = OUT_DIR / "cipher_phase_images"
    cipher_dir.mkdir(parents=True, exist_ok=True)

    for index, (image_name, image_path) in enumerate(IMAGE_LIST):
        print(f"Processing {image_name} ...")

        plain_u8 = read_gray_512_u8(image_path)
        plain01 = plain_u8.astype(np.float64) / 255.0

        hologram, phi, key = base.encrypt(
            plain01,
            cr=CR,
            x0=X0,
            r=R,
            seed=SEED + index,
        )

        cipher_phase_u8 = phase_cipher_uint8(hologram)

        output_path = (
            cipher_dir
            / f"{image_name.lower()}_cipher_phase.png"
        )

        success = cv2.imwrite(
            str(output_path),
            cipher_phase_u8,
        )

        if not success:
            raise RuntimeError(
                f"Failed to save cipher phase image: {output_path}"
            )

        plain_images.append(plain_u8)
        cipher_images.append(cipher_phase_u8)

    return plain_images, cipher_images


# =========================================================
# 3. Adjacent-pixel pairs and Pearson correlation
# =========================================================

def get_adjacent_pairs(
    image_u8: np.ndarray,
    direction: str,
):
    """
    Extract adjacent-pixel pairs.

    horizontal:
        (i,j) and (i,j+1)

    vertical:
        (i,j) and (i+1,j)

    diagonal:
        (i,j) and (i+1,j+1)
    """
    if direction == "horizontal":
        x = image_u8[:, :-1].reshape(-1)
        y = image_u8[:, 1:].reshape(-1)

    elif direction == "vertical":
        x = image_u8[:-1, :].reshape(-1)
        y = image_u8[1:, :].reshape(-1)

    elif direction == "diagonal":
        x = image_u8[:-1, :-1].reshape(-1)
        y = image_u8[1:, 1:].reshape(-1)

    else:
        raise ValueError(
            f"Unknown direction: {direction}"
        )

    return (
        x.astype(np.float64),
        y.astype(np.float64),
    )


def pearson_correlation(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """
    Calculate the Pearson correlation coefficient using all pairs.
    """
    if x.size != y.size:
        raise ValueError("x and y must have the same length.")

    if x.size < 2:
        return 0.0

    x_std = float(np.std(x))
    y_std = float(np.std(y))

    if x_std < 1e-12 or y_std < 1e-12:
        return 0.0

    return float(
        np.corrcoef(x, y)[0, 1]
    )


def random_sample_pairs(
    x: np.ndarray,
    y: np.ndarray,
    number: int,
    seed: int,
):
    """
    Randomly sample adjacent-pixel pairs for plotting only.
    """
    total = len(x)

    if total <= number:
        return x, y

    random_generator = np.random.default_rng(seed)

    indices = random_generator.choice(
        total,
        size=number,
        replace=False,
    )

    return x[indices], y[indices]


def calculate_all_correlations(
    plain_images: list,
    cipher_images: list,
):
    """
    Calculate all plaintext/ciphertext correlation coefficients.
    """
    rows = []

    image_groups = [
        ("Plaintext", plain_images),
        ("Ciphertext", cipher_images),
    ]

    for image_type, images in image_groups:
        for direction, direction_label in DIRECTIONS:
            for image_index, image_u8 in enumerate(images):
                image_name = IMAGE_LIST[image_index][0]

                x, y = get_adjacent_pairs(
                    image_u8,
                    direction,
                )

                correlation = pearson_correlation(
                    x,
                    y,
                )

                rows.append({
                    "image": image_name,
                    "image_type": image_type,
                    "direction": direction_label,
                    "correlation": correlation,
                    "number_of_pairs": int(x.size),
                })

    return rows


def build_correlation_map(rows: list) -> dict:
    """
    Build a dictionary for convenient value lookup while plotting.
    """
    return {
        (
            row["image_type"],
            row["direction"].lower(),
            row["image"],
        ): row["correlation"]
        for row in rows
    }


# =========================================================
# 4. CSV output
# =========================================================

def save_long_csv(rows: list) -> Path:
    """
    Save one row per image/type/direction.
    """
    csv_path = OUT_DIR / "correlation_coefficients.csv"

    fieldnames = [
        "image",
        "image_type",
        "direction",
        "correlation",
        "number_of_pairs",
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

    return csv_path


def save_wide_csv(rows: list) -> Path:
    """
    Save one row per image with six correlation columns.
    """
    correlation_map = build_correlation_map(rows)

    wide_rows = []

    for image_name, _ in IMAGE_LIST:
        wide_rows.append({
            "image": image_name,
            "plain_horizontal": correlation_map[
                ("Plaintext", "horizontal", image_name)
            ],
            "plain_vertical": correlation_map[
                ("Plaintext", "vertical", image_name)
            ],
            "plain_diagonal": correlation_map[
                ("Plaintext", "diagonal", image_name)
            ],
            "cipher_horizontal": correlation_map[
                ("Ciphertext", "horizontal", image_name)
            ],
            "cipher_vertical": correlation_map[
                ("Ciphertext", "vertical", image_name)
            ],
            "cipher_diagonal": correlation_map[
                ("Ciphertext", "diagonal", image_name)
            ],
        })

    csv_path = OUT_DIR / "correlation_coefficients_wide.csv"

    fieldnames = [
        "image",
        "plain_horizontal",
        "plain_vertical",
        "plain_diagonal",
        "cipher_horizontal",
        "cipher_vertical",
        "cipher_diagonal",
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
        writer.writerows(wide_rows)

    return csv_path


def print_correlation_results(rows: list) -> None:
    """
    Print the coefficient table in the terminal.
    """
    correlation_map = build_correlation_map(rows)

    print("\n" + "=" * 112)
    print("Adjacent-pixel Pearson correlation coefficients")
    print("=" * 112)

    header = (
        f"{'Image':12s} | "
        f"{'Plain-H':>10s} {'Plain-V':>10s} {'Plain-D':>10s} | "
        f"{'Cipher-H':>10s} {'Cipher-V':>10s} {'Cipher-D':>10s}"
    )

    print(header)
    print("-" * len(header))

    for image_name, _ in IMAGE_LIST:
        values = [
            correlation_map[("Plaintext", "horizontal", image_name)],
            correlation_map[("Plaintext", "vertical", image_name)],
            correlation_map[("Plaintext", "diagonal", image_name)],
            correlation_map[("Ciphertext", "horizontal", image_name)],
            correlation_map[("Ciphertext", "vertical", image_name)],
            correlation_map[("Ciphertext", "diagonal", image_name)],
        ]

        print(
            f"{image_name:12s} | "
            f"{values[0]:10.6f} {values[1]:10.6f} {values[2]:10.6f} | "
            f"{values[3]:10.6f} {values[4]:10.6f} {values[5]:10.6f}"
        )

    print("=" * 112)


# =========================================================
# 5. Plotting helpers
# =========================================================

def add_correlation_value_box(
    axis,
    image_type: str,
    direction: str,
    correlation_map: dict,
) -> None:
    """
    Add all four numerical correlation coefficients to a 3D subplot.
    """
    direction_key = direction.lower()

    lines = []

    for image_name, _ in IMAGE_LIST:
        value = correlation_map[
            (image_type, direction_key, image_name)
        ]

        lines.append(
            f"{image_name}: r={value:.4f}"
        )

    axis.text2D(
        0.015,
        0.985,
        "\n".join(lines),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        color="black",
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "white",
            "edgecolor": "0.45",
            "linewidth": 0.7,
            "alpha": 0.92,
        },
    )


def plot_direction_scatter(
    axis,
    images: list,
    direction: str,
    image_type: str,
    correlation_map: dict,
) -> None:
    """
    Plot four images in one 3D adjacent-pixel correlation subplot.

    x-axis:
        Pixel value

    y-axis:
        Image category

    z-axis:
        Adjacent pixel value
    """
    y_positions = np.arange(
        len(IMAGE_LIST)
    )

    image_labels = [
        image_name
        for image_name, _ in IMAGE_LIST
    ]

    for image_index, image_u8 in enumerate(images):
        x_all, y_all = get_adjacent_pairs(
            image_u8,
            direction,
        )

        x_plot, y_plot = random_sample_pairs(
            x_all,
            y_all,
            POINTS_PER_IMAGE,
            seed=(
                1234
                + image_index
                + {
                    "horizontal": 0,
                    "vertical": 100,
                    "diagonal": 200,
                }[direction]
            ),
        )

        random_generator = np.random.default_rng(
            1000 + image_index
        )

        category_axis_values = np.full_like(
            x_plot,
            fill_value=float(image_index),
            dtype=np.float64,
        )

        category_axis_values += random_generator.uniform(
            -Y_JITTER,
            Y_JITTER,
            size=len(category_axis_values),
        )

        axis.scatter(
            x_plot,
            category_axis_values,
            y_plot,
            s=1.15,
            c=COLORS[image_index],
            alpha=0.72,
            linewidths=0,
            depthshade=False,
        )

    axis.set_xlim(0, 255)
    axis.set_ylim(-0.30, len(IMAGE_LIST) - 0.20)
    axis.set_zlim(0, 255)

    axis.set_xticks(
        [0, 50, 100, 150, 200, 250]
    )

    axis.set_yticks(y_positions)
    axis.set_yticklabels(
        image_labels,
        fontsize=9,
    )

    axis.set_zticks(
        [0, 50, 100, 150, 200, 250]
    )

    axis.tick_params(
        axis="x",
        labelsize=10,
        pad=0,
    )

    axis.tick_params(
        axis="y",
        labelsize=9,
        pad=0,
    )

    axis.tick_params(
        axis="z",
        labelsize=10,
        pad=0,
    )

    axis.set_xlabel(
        "Pixel value",
        labelpad=8,
        fontsize=11,
    )

    axis.set_zlabel(
        "Adjacent pixel value",
        labelpad=8,
        fontsize=11,
    )

    direction_title = {
        "horizontal": "Horizontal",
        "vertical": "Vertical",
        "diagonal": "Diagonal",
    }[direction]

    axis.set_title(
        f"{image_type}: {direction_title}",
        fontsize=12,
        pad=8,
    )

    # Viewpoint close to the original reference figure.
    axis.view_init(
        elev=34,
        azim=-128,
    )

    axis.set_box_aspect(
        (1.25, 0.88, 1.0)
    )

    axis.grid(True)

    axis.xaxis.pane.set_facecolor(
        (1.0, 1.0, 1.0, 0.0)
    )
    axis.yaxis.pane.set_facecolor(
        (1.0, 1.0, 1.0, 0.0)
    )
    axis.zaxis.pane.set_facecolor(
        (1.0, 1.0, 1.0, 0.0)
    )

    axis.xaxis.pane.set_edgecolor("0.7")
    axis.yaxis.pane.set_edgecolor("0.7")
    axis.zaxis.pane.set_edgecolor("0.7")

    add_correlation_value_box(
        axis,
        image_type,
        direction,
        correlation_map,
    )


def save_figure_compatible(
    figure,
    file_stem: str,
):
    """
    Save PNG, TIFF and PDF with a white, nontransparent background.
    """
    png_path = OUT_DIR / f"{file_stem}.png"
    tiff_path = OUT_DIR / f"{file_stem}.tiff"
    pdf_path = OUT_DIR / f"{file_stem}.pdf"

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

    # Rewrite PNG as a standard three-channel image for Windows compatibility.
    compatible_png = cv2.imread(
        str(png_path),
        cv2.IMREAD_COLOR,
    )

    if compatible_png is not None:
        cv2.imwrite(
            str(png_path),
            compatible_png,
        )

    return png_path, tiff_path, pdf_path


# =========================================================
# 6. Main 3D scatter figure
# =========================================================

def create_correlation_scatter_figure(
    plain_images: list,
    cipher_images: list,
    correlation_rows: list,
):
    """
    Create a 2x3 figure with correlation values displayed inside each subplot.
    """
    correlation_map = build_correlation_map(
        correlation_rows
    )

    plt.rcParams["font.family"] = (
        "Times New Roman"
    )
    plt.rcParams["axes.unicode_minus"] = False

    figure = plt.figure(
        figsize=(18.0, 11.3),
        dpi=300,
    )

    axes = [
        figure.add_subplot(2, 3, index, projection="3d")
        for index in range(1, 7)
    ]

    plot_direction_scatter(
        axes[0],
        plain_images,
        "horizontal",
        "Plaintext",
        correlation_map,
    )

    plot_direction_scatter(
        axes[1],
        plain_images,
        "vertical",
        "Plaintext",
        correlation_map,
    )

    plot_direction_scatter(
        axes[2],
        plain_images,
        "diagonal",
        "Plaintext",
        correlation_map,
    )

    plot_direction_scatter(
        axes[3],
        cipher_images,
        "horizontal",
        "Ciphertext",
        correlation_map,
    )

    plot_direction_scatter(
        axes[4],
        cipher_images,
        "vertical",
        "Ciphertext",
        correlation_map,
    )

    plot_direction_scatter(
        axes[5],
        cipher_images,
        "diagonal",
        "Ciphertext",
        correlation_map,
    )

    plt.subplots_adjust(
        left=0.025,
        right=0.985,
        top=0.955,
        bottom=0.105,
        wspace=0.04,
        hspace=0.12,
    )

    figure.canvas.draw()

    panel_labels = [
        "(a)",
        "(b)",
        "(c)",
        "(d)",
        "(e)",
        "(f)",
    ]

    for axis, label in zip(
        axes,
        panel_labels,
    ):
        position = axis.get_position()
        center_x = (
            position.x0 + position.x1
        ) / 2.0

        label_y = (
            position.y0 - 0.026
        )

        figure.text(
            center_x,
            label_y,
            label,
            ha="center",
            va="center",
            fontsize=18,
        )

    output_paths = save_figure_compatible(
        figure,
        "correlation_3d_plain_cipher_with_values",
    )

    plt.close(figure)

    return output_paths


# =========================================================
# 7. Numerical coefficient table figure
# =========================================================

def create_correlation_table_figure(rows: list):
    """
    Create a standalone numerical table figure for paper use.
    """
    correlation_map = build_correlation_map(rows)

    column_labels = [
        "Image",
        "Plain-H",
        "Plain-V",
        "Plain-D",
        "Cipher-H",
        "Cipher-V",
        "Cipher-D",
    ]

    table_data = []

    for image_name, _ in IMAGE_LIST:
        table_data.append([
            image_name,
            f"{correlation_map[('Plaintext', 'horizontal', image_name)]:.6f}",
            f"{correlation_map[('Plaintext', 'vertical', image_name)]:.6f}",
            f"{correlation_map[('Plaintext', 'diagonal', image_name)]:.6f}",
            f"{correlation_map[('Ciphertext', 'horizontal', image_name)]:.6f}",
            f"{correlation_map[('Ciphertext', 'vertical', image_name)]:.6f}",
            f"{correlation_map[('Ciphertext', 'diagonal', image_name)]:.6f}",
        ])

    plt.rcParams["font.family"] = "Times New Roman"

    figure, axis = plt.subplots(
        figsize=(12.8, 3.5),
        dpi=300,
    )

    axis.axis("off")

    table = axis.table(
        cellText=table_data,
        colLabels=column_labels,
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[
            0.16,
            0.14,
            0.14,
            0.14,
            0.14,
            0.14,
            0.14,
        ],
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.0, 1.75)

    for (row_index, column_index), cell in table.get_celld().items():
        cell.set_edgecolor("black")
        cell.set_linewidth(0.8)

        if row_index == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("0.90")
        else:
            cell.set_facecolor("white")

    axis.set_title(
        "Adjacent-pixel Pearson correlation coefficients",
        fontsize=14,
        pad=10,
    )

    output_paths = save_figure_compatible(
        figure,
        "correlation_coefficients_table",
    )

    plt.close(figure)

    return output_paths


# =========================================================
# 8. Main
# =========================================================

def main():
    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "3D adjacent-pixel correlation analysis "
        "with numerical Pearson coefficients"
    )
    print("=" * 100)

    plain_images, cipher_images = (
        prepare_plain_and_cipher_images()
    )

    correlation_rows = calculate_all_correlations(
        plain_images,
        cipher_images,
    )

    print_correlation_results(
        correlation_rows
    )

    long_csv_path = save_long_csv(
        correlation_rows
    )

    wide_csv_path = save_wide_csv(
        correlation_rows
    )

    print("\nCreating 3D correlation scatter figure...")

    scatter_paths = create_correlation_scatter_figure(
        plain_images,
        cipher_images,
        correlation_rows,
    )

    print("Creating numerical coefficient table figure...")

    table_paths = create_correlation_table_figure(
        correlation_rows
    )

    print("\n" + "=" * 100)
    print("Finished.")
    print("Saved files:")
    print(" ", long_csv_path)
    print(" ", wide_csv_path)

    for path in scatter_paths:
        print(" ", path)

    for path in table_paths:
        print(" ", path)

    print("=" * 100)


if __name__ == "__main__":
    main()
