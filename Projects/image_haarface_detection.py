"""Detect faces in image files using OpenCV's Haar cascade.

By default, reads JPG/JPEG/PNG images beside this script and writes annotated
copies to a `face_detection_output` folder. Use --show to preview each result.

Dependency: pip install opencv-python
"""

import argparse
from pathlib import Path

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CASCADE = SCRIPT_DIR / "haarcascade_frontalface_default.xml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def detect_faces(image_path: Path, detector: cv2.CascadeClassifier) -> tuple[object, int]:
    """Read an image and return an annotated image and the face count."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.25,
        minNeighbors=3,
        minSize=(30, 30),
    )

    annotated = image.copy()
    for x, y, width, height in faces:
        cv2.rectangle(annotated, (x, y), (x + width, y + height), (0, 255, 0), 2)
    return annotated, len(faces)


def main() -> int:
    parser = argparse.ArgumentParser(description="Detect faces in image files.")
    parser.add_argument(
        "--images",
        type=Path,
        default=SCRIPT_DIR,
        help="Folder containing JPG, JPEG, or PNG images (default: script folder).",
    )
    parser.add_argument(
        "--cascade",
        type=Path,
        default=DEFAULT_CASCADE,
        help="Path to haarcascade_frontalface_default.xml.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=SCRIPT_DIR / "face_detection_output",
        help="Folder for annotated output images.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display each annotated image in a window (requires a desktop GUI).",
    )
    args = parser.parse_args()

    if not args.images.is_dir():
        parser.error(f"Image folder does not exist: {args.images}")
    if not args.cascade.is_file():
        parser.error(
            f"Haar cascade XML not found: {args.cascade}. "
            "Place haarcascade_frontalface_default.xml beside this script or pass --cascade."
        )

    detector = cv2.CascadeClassifier(str(args.cascade))
    if detector.empty():
        parser.error(f"Could not load Haar cascade: {args.cascade}")

    # Only scan the input directory itself; output files are kept in a subfolder.
    image_paths = sorted(
        path for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        print(f"No JPG, JPEG, or PNG images found in: {args.images}")
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    processed = 0
    for image_path in image_paths:
        try:
            annotated, face_count = detect_faces(image_path, detector)
        except ValueError as error:
            print(f"Skipping {image_path.name}: {error}")
            continue

        output_path = args.output / f"{image_path.stem}_faces{image_path.suffix}"
        if not cv2.imwrite(str(output_path), annotated):
            print(f"Could not write output image: {output_path}")
            continue

        processed += 1
        print(f"{image_path.name}: found {face_count} face(s); saved {output_path}")
        if args.show:
            cv2.imshow("Face detection (press any key for next image)", annotated)
            cv2.waitKey(0)

    if args.show:
        cv2.destroyAllWindows()
    print(f"Finished: processed {processed} of {len(image_paths)} image(s).")
    return 0 if processed else 1


if __name__ == "__main__":
    raise SystemExit(main())
