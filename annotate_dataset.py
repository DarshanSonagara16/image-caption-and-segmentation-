import os
import sys
import argparse
from typing import List

# Ensure project root is on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.segmentation import setup_detectron_model, detect_objects  # type: ignore
from app.utils import infer_activity_from_objects, build_caption_from_objects, save_activity_annotation  # type: ignore


def find_images(images_dir: str) -> List[str]:
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    paths = []
    for root, _, files in os.walk(images_dir):
        for f in files:
            if os.path.splitext(f)[1].lower() in exts:
                paths.append(os.path.join(root, f))
    return paths


def annotate_images(images_dir: str):
    print(f"Loading Detectron2 predictor...")
    predictor = setup_detectron_model()
    if predictor is None:
        print("Warning: Detectron2 predictor is not available. No objects will be detected.")

    images = find_images(images_dir)
    if not images:
        print(f"No images found in {images_dir}")
        return

    print(f"Found {len(images)} images. Annotating...")
    count = 0
    for idx, img_path in enumerate(images, 1):
        try:
            objects = detect_objects(img_path, predictor) if predictor is not None else []
            activity = infer_activity_from_objects(objects) if objects else None
            caption = build_caption_from_objects(objects, activity)
            save_activity_annotation(img_path, objects, activity, caption)
            count += 1
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(images)} images...")
        except Exception as e:
            # Continue on errors per image
            print(f"Error annotating {img_path}: {e}")
            continue

    print(f"Done. Wrote annotations for {count} images to dataset/activity_annotations.csv")


def main():
    parser = argparse.ArgumentParser(description="Annotate dataset images with detected objects, inferred activity, and captions.")
    parser.add_argument('--images-dir', default=os.path.join(PROJECT_ROOT, 'dataset', 'coco', 'train2017'),
                        help='Directory containing images to annotate (default: dataset/coco/train2017)')
    args = parser.parse_args()

    annotate_images(args.images_dir)


if __name__ == '__main__':
    main()
