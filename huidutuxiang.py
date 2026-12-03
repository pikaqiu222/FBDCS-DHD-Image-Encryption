# -*- coding: utf-8 -*-
"""
Convert four test images to 512×512 grayscale images.

Images:
    Cameraman
    Peppers
    Boat
    Baboon

Outputs:
    results_gray_images/
        cameraman_gray.png
        cameraman_gray.tiff
        peppers_gray.png
        peppers_gray.tiff
        boat_gray.png
        boat_gray.tiff
        baboon_gray.png
        baboon_gray.tiff

        four_gray_images_with_names.png
        four_gray_images_with_names.tiff
        four_gray_images_with_labels.png
        four_gray_images_with_labels.tiff

Run:
    python convert_four_images_to_gray.py
"""

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


# =========================================================
# 1. Image paths
# =========================================================

IMAGE_LIST = [
    ("Cameraman", r"E:\Dataset\cameraman.tif"),
    ("Peppers", r"E:\Dataset\Peppers.tiff"),
    ("Boat", r"E:\Dataset\boat.512.tiff"),
    ("Baboon", r"E:\Dataset\Baboon.tiff"),
]

OUTPUT_DIR = Path(
    r"E:\Pythonxm\xuanzejiami\results_gray_images"
)

TARGET_SIZE = (512, 512)


# =========================================================
# 2. Read and convert image
# =========================================================

def read_and_convert_to_gray(image_path: str) -> np.ndarray:
    """
    Read an image and convert it to a 512×512 grayscale uint8 image.

    Returns:
        gray_u8: uint8 image with range [0, 255]
    """
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    # 使用 IMREAD_UNCHANGED，避免强制改变原始通道结构
    image = cv2.imread(
        str(path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise RuntimeError(f"Failed to read image: {image_path}")

    # 根据图像通道情况进行灰度转换
    if image.ndim == 2:
        # 已经是灰度图
        gray = image

    elif image.ndim == 3:
        if image.shape[2] == 3:
            # OpenCV 默认读取顺序为 BGR
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        elif image.shape[2] == 4:
            # 带透明通道的 BGRA 图像
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2GRAY
            )

        else:
            raise ValueError(
                f"Unsupported channel number: {image.shape[2]}"
            )

    else:
        raise ValueError(
            f"Unsupported image dimensions: {image.shape}"
        )

    # 统一转换为 uint8
    if gray.dtype != np.uint8:
        gray_float = gray.astype(np.float64)

        gray_min = float(np.min(gray_float))
        gray_max = float(np.max(gray_float))

        if gray_max > gray_min:
            gray_float = (
                (gray_float - gray_min)
                / (gray_max - gray_min)
                * 255.0
            )
        else:
            gray_float = np.zeros_like(gray_float)

        gray = np.clip(
            gray_float,
            0,
            255
        ).astype(np.uint8)

    # 统一尺寸为 512×512
    if gray.shape[:2] != (
        TARGET_SIZE[1],
        TARGET_SIZE[0],
    ):
        gray = cv2.resize(
            gray,
            TARGET_SIZE,
            interpolation=cv2.INTER_AREA
        )

    return gray


# =========================================================
# 3. Save individual images
# =========================================================

def save_individual_gray_images(gray_images: dict) -> None:
    """
    Save each grayscale image as PNG and TIFF.
    """
    for image_name, gray_image in gray_images.items():
        file_stem = image_name.lower()

        png_path = OUTPUT_DIR / f"{file_stem}_gray.png"
        tiff_path = OUTPUT_DIR / f"{file_stem}_gray.tiff"

        png_success = cv2.imwrite(
            str(png_path),
            gray_image
        )

        tiff_success = cv2.imwrite(
            str(tiff_path),
            gray_image
        )

        if not png_success:
            raise RuntimeError(
                f"Failed to save PNG: {png_path}"
            )

        if not tiff_success:
            raise RuntimeError(
                f"Failed to save TIFF: {tiff_path}"
            )

        print(f"Saved: {png_path}")
        print(f"Saved: {tiff_path}")


# =========================================================
# 4. Create display figure with names
# =========================================================

def create_figure_with_names(gray_images: dict) -> None:
    """
    Create a 1×4 figure with image names and panel labels.
    """
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(13.5, 3.8),
        dpi=300
    )

    panel_labels = ["(a)", "(b)", "(c)", "(d)"]

    for ax, (image_name, gray_image), label in zip(
        axes,
        gray_images.items(),
        panel_labels,
    ):
        ax.imshow(
            gray_image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.set_title(
            image_name,
            fontsize=15,
            pad=8
        )

        ax.axis("off")

        ax.text(
            0.5,
            -0.075,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=16
        )

    plt.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.88,
        bottom=0.13,
        wspace=0.04
    )

    png_path = (
        OUTPUT_DIR
        / "four_gray_images_with_names.png"
    )

    tiff_path = (
        OUTPUT_DIR
        / "four_gray_images_with_names.tiff"
    )

    pdf_path = (
        OUTPUT_DIR
        / "four_gray_images_with_names.pdf"
    )

    plt.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03
    )

    plt.savefig(
        tiff_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
        pil_kwargs={"compression": "tiff_lzw"}
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.03
    )

    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {tiff_path}")
    print(f"Saved: {pdf_path}")


# =========================================================
# 5. Create figure with only panel labels
# =========================================================

def create_figure_with_labels_only(gray_images: dict) -> None:
    """
    Create a clean 1×4 paper figure without image names.
    Only panel labels (a)–(d) are shown.
    """
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(13.5, 3.6),
        dpi=300
    )

    panel_labels = ["(a)", "(b)", "(c)", "(d)"]

    for ax, gray_image, label in zip(
        axes,
        gray_images.values(),
        panel_labels,
    ):
        ax.imshow(
            gray_image,
            cmap="gray",
            vmin=0,
            vmax=255
        )

        ax.axis("off")

        ax.text(
            0.5,
            -0.055,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=17
        )

    plt.subplots_adjust(
        left=0.01,
        right=0.99,
        top=0.99,
        bottom=0.10,
        wspace=0.025
    )

    png_path = (
        OUTPUT_DIR
        / "four_gray_images_with_labels.png"
    )

    tiff_path = (
        OUTPUT_DIR
        / "four_gray_images_with_labels.tiff"
    )

    pdf_path = (
        OUTPUT_DIR
        / "four_gray_images_with_labels.pdf"
    )

    plt.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03
    )

    plt.savefig(
        tiff_path,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.03,
        pil_kwargs={"compression": "tiff_lzw"}
    )

    plt.savefig(
        pdf_path,
        bbox_inches="tight",
        pad_inches=0.03
    )

    plt.close(fig)

    print(f"Saved: {png_path}")
    print(f"Saved: {tiff_path}")
    print(f"Saved: {pdf_path}")


# =========================================================
# 6. Main
# =========================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    gray_images = {}

    print("=" * 70)
    print("Converting four test images to grayscale")
    print("=" * 70)

    for image_name, image_path in IMAGE_LIST:
        print(f"\nProcessing: {image_name}")
        print(f"Input path: {image_path}")

        gray_image = read_and_convert_to_gray(
            image_path
        )

        gray_images[image_name] = gray_image

        print(
            f"Shape: {gray_image.shape}, "
            f"dtype: {gray_image.dtype}, "
            f"range: [{gray_image.min()}, "
            f"{gray_image.max()}]"
        )

    print("\nSaving individual grayscale images...")
    save_individual_gray_images(gray_images)

    print("\nCreating combined figure with image names...")
    create_figure_with_names(gray_images)

    print("\nCreating combined figure with panel labels only...")
    create_figure_with_labels_only(gray_images)

    print("\n" + "=" * 70)
    print("Finished.")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()