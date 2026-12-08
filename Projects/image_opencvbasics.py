"""OpenCV basics: load, transform, draw on, and inspect images.

By default, the script reads `lion.jpg` beside this file and saves examples to
`opencv_basics_output/`. Use --image PATH for another input image and --no-show
for a non-interactive run.

Dependency: pip install opencv-python matplotlib numpy
"""

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def load_image(path: Path) -> np.ndarray:
    """Load a color image with OpenCV or raise a useful error."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def make_drawing_examples() -> np.ndarray:
    """Draw a rectangle, circles, line, text, and polygon on a blank canvas."""
    canvas = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.rectangle(canvas, (70, 70), (440, 300), (100, 200, 255), thickness=5)
    cv2.circle(canvas, (160, 185), 55, (50, 150, 200), thickness=-1)
    cv2.circle(canvas, (350, 185), 55, (200, 100, 255), thickness=4)
    cv2.line(canvas, (30, 460), (480, 340), (0, 255, 0), thickness=4)
    cv2.putText(
        canvas, "OpenCV", (125, 420), cv2.FONT_HERSHEY_SIMPLEX,
        1.5, (255, 255, 255), thickness=3, lineType=cv2.LINE_AA,
    )
    polygon = np.array([[250, 320], [300, 270], [370, 320], [310, 360]], dtype=np.int32)
    cv2.polylines(canvas, [polygon], isClosed=True, color=(255, 255, 0), thickness=4)
    return canvas


def save_image(path: Path, image: np.ndarray) -> None:
    """Write an image, checking for OpenCV write errors."""
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save image: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run practical OpenCV image examples.")
    parser.add_argument(
        "--image", type=Path, default=SCRIPT_DIR / "lion.jpg",
        help="Image to read (default: lion.jpg beside this script).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=SCRIPT_DIR / "opencv_basics_output",
        help="Directory for generated example images.",
    )
    parser.add_argument("--no-show", action="store_true", help="Save examples without opening plot windows.")
    args = parser.parse_args()

    image = load_image(args.image)
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(image, (max(1, width // 2), max(1, height // 2)))
    blurred = cv2.GaussianBlur(image, (5, 5), sigmaX=0)
    edges = cv2.Canny(gray, threshold1=80, threshold2=160)
    drawing = make_drawing_examples()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_image(args.output_dir / "original.jpg", image)
    save_image(args.output_dir / "grayscale.jpg", gray)
    save_image(args.output_dir / "resized.jpg", resized)
    save_image(args.output_dir / "blurred.jpg", blurred)
    save_image(args.output_dir / "edges.jpg", edges)
    save_image(args.output_dir / "drawing_examples.png", drawing)
    print(f"Input image: {args.image} ({width} x {height})")
    print(f"Saved original, grayscale, resize, blur, edge, and drawing examples to {args.output_dir}")

    if not args.no_show:
        # OpenCV stores color as BGR; Matplotlib expects RGB.
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        images = [
            (cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "Original"),
            (gray, "Grayscale"),
            (cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), "Half-size resize"),
            (cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB), "Gaussian blur"),
            (edges, "Canny edges"),
            (cv2.cvtColor(drawing, cv2.COLOR_BGR2RGB), "Drawing examples"),
        ]
        for ax, (pixels, title) in zip(axes.flat, images):
            ax.imshow(pixels, cmap="gray" if pixels.ndim == 2 else None)
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
