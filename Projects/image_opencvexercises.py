"""Runnable class-based versions of the notebook's basic OpenCV exercises.

Examples::

    python OpenCV_Exercises.py
    python OpenCV_Exercises.py --image PetImages/Cat/0.jpg --show

The script saves all results under ``opencv_exercise_output`` and uses a
locally available sample image if no ``lion.jpg`` was supplied.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np


class OpenCVImageExercises:
    """Load one image and apply the transformations shown in the notebook."""

    def __init__(self, image_path: str | Path) -> None:
        self.image_path = Path(image_path)
        image = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {self.image_path}")
        self.image = image
        self.gray: Optional[np.ndarray] = None
        self.results: dict[str, np.ndarray] = {}

    @staticmethod
    def find_default_image(script_dir: Path) -> Path:
        """Find the notebook's lion image or a usable image already in project."""
        candidates = [
            script_dir / "lion.jpg",
            script_dir / "opencv_basics_output" / "original.jpg",
        ]
        candidates.extend(sorted((script_dir / "PetImages" / "Cat").glob("*.jpg")))
        candidates.extend(sorted((script_dir / "PetImages" / "Dog").glob("*.jpg")))
        for path in candidates:
            if path.is_file() and cv2.imread(str(path), cv2.IMREAD_COLOR) is not None:
                return path
        raise FileNotFoundError(
            f"No sample image found. Add lion.jpg to {script_dir} or pass --image PATH."
        )

    def convert_to_grayscale(self) -> np.ndarray:
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.results["grayscale"] = self.gray
        return self.gray

    def blur(self, kernel_size: int = 15) -> np.ndarray:
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("Gaussian blur kernel_size must be a positive odd number")
        output = cv2.GaussianBlur(self.image, (kernel_size, kernel_size), sigmaX=0)
        self.results["blurred"] = output
        return output

    def draw_shapes(self) -> np.ndarray:
        """Draw a green rectangle and filled red circle on an image copy."""
        output = self.image.copy()
        height, width = output.shape[:2]
        # Coordinates are clipped so the example also works on small images.
        first = (min(20, width - 1), min(20, height - 1))
        second = (min(200, width - 1), min(150, height - 1))
        cv2.rectangle(output, first, second, (0, 255, 0), thickness=2)
        center = (width // 2, height // 2)
        radius = max(1, min(60, width // 8, height // 8))
        cv2.circle(output, center, radius, (0, 0, 255), thickness=-1)
        self.results["shapes"] = output
        return output

    def detect_edges(self, threshold1: int = 100, threshold2: int = 200) -> np.ndarray:
        if not 0 <= threshold1 < threshold2 <= 255:
            raise ValueError("Canny thresholds must satisfy 0 <= threshold1 < threshold2 <= 255")
        gray = self.gray if self.gray is not None else self.convert_to_grayscale()
        output = cv2.Canny(gray, threshold1, threshold2)
        self.results["edges"] = output
        return output

    def resize(self, width: int = 200, height: int = 200) -> np.ndarray:
        if width < 1 or height < 1:
            raise ValueError("resize width and height must be positive")
        output = cv2.resize(self.image, (width, height), interpolation=cv2.INTER_AREA)
        self.results["resized"] = output
        return output

    def rotate(self, degrees: float = 90.0) -> np.ndarray:
        height, width = self.image.shape[:2]
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, degrees, 1.0)
        output = cv2.warpAffine(self.image, matrix, (width, height))
        self.results["rotated"] = output
        return output

    def equalize_histogram(self) -> np.ndarray:
        gray = self.gray if self.gray is not None else self.convert_to_grayscale()
        output = cv2.equalizeHist(gray)
        self.results["equalized"] = output
        return output

    def run_all(self) -> dict[str, np.ndarray]:
        """Run each exercise and keep generated arrays by descriptive name."""
        self.results["original"] = self.image.copy()
        self.convert_to_grayscale()
        self.blur()
        self.draw_shapes()
        self.detect_edges()
        self.resize()
        self.rotate()
        self.equalize_histogram()
        return self.results

    def save_results(self, output_dir: str | Path) -> list[Path]:
        """Save every generated result to disk and return the written paths."""
        if not self.results:
            self.run_all()
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for name, image in self.results.items():
            path = destination / f"{name}.jpg"
            if not cv2.imwrite(str(path), image):
                raise OSError(f"Could not save image: {path}")
            written.append(path)
        return written

    def show_results(self) -> None:
        """Display generated images in windows until a key is pressed."""
        if not self.results:
            self.run_all()
        for name, image in self.results.items():
            cv2.imshow(name.replace("_", " ").title(), image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main(argv: Optional[Sequence[str]] = None) -> int:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="input image (default: local lion/sample image)")
    parser.add_argument(
        "--output-dir", type=Path, default=script_dir / "opencv_exercise_output",
        help="directory for saved outputs",
    )
    parser.add_argument("--show", action="store_true", help="open OpenCV windows after saving")
    args = parser.parse_args(argv)
    image_path = args.image or OpenCVImageExercises.find_default_image(script_dir)
    exercise = OpenCVImageExercises(image_path)
    results = exercise.run_all()
    written = exercise.save_results(args.output_dir)
    height, width = exercise.image.shape[:2]
    print(f"Input image: {image_path} ({width} x {height})")
    print("Exercises completed: grayscale, Gaussian blur, shape drawing, Canny edges, resize, rotate, histogram equalization")
    print(f"Saved {len(written)} result images to {args.output_dir}")
    if args.show:
        exercise.show_results()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
