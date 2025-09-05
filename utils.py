# Utility functions for preprocessing and visualization
import os
import csv
import string
import uuid
import cv2
import textwrap
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from app.config import IMAGE_SIZE, ALLOWED_EXTENSIONS
from collections import Counter

# Clean caption text by removing punctuation and lowercasing
def clean_caption_text(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return f"startseq {text.strip()} endseq"

# Save uploaded image with a unique filename
def save_uploaded_file(file, output_dir):
    filename = generate_unique_filename(file.filename)
    full_path = os.path.join(output_dir, filename)
    file.save(full_path)
    return full_path

# Generate a unique filename using UUID
def generate_unique_filename(filename):
    ext = filename.rsplit('.', 1)[-1]
    return f"{uuid.uuid4().hex}.{ext}"

# Load and preprocess image for CNN model
def load_image_tensor(image_path):
    img = load_img(image_path, target_size=IMAGE_SIZE)
    img_array = img_to_array(img)
    img_array = preprocess_input(img_array)
    return img_array.reshape((1, *img_array.shape))

# Check if file is allowed based on extension
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def draw_caption_on_image(image, caption, font_scale=0.7, thickness=2):
    """Overlay multiline caption text on the bottom of the image with a background box.

    Args:
        image: numpy array (BGR) image to draw on.
        caption: string caption to render.
        font_scale: OpenCV font scale.
        thickness: OpenCV text thickness.

    Returns:
        Image array with caption rendered. Returns original image if caption is empty or image is None.
    """
    try:
        if image is None or not isinstance(caption, str) or caption.strip() == "":
            return image

        h, w = image.shape[:2]
        max_chars_per_line = max(10, min(60, w // 12))  # adaptive wrap based on width
        lines = textwrap.wrap(caption.strip(), width=max_chars_per_line)
        if not lines:
            return image

        font = cv2.FONT_HERSHEY_SIMPLEX
        line_height = int(24 * font_scale) + thickness + 6
        padding = 10
        box_height = padding * 2 + line_height * len(lines)

        # Draw semi-transparent rectangle at bottom
        overlay = image.copy()
        cv2.rectangle(overlay, (0, h - box_height), (w, h), (0, 0, 0), -1)
        alpha = 0.5
        image = cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

        # Draw text lines
        y = h - box_height + padding + int(18 * font_scale)
        for line in lines:
            (text_w, text_h), _ = cv2.getTextSize(line, font, font_scale, thickness)
            x = max(padding, (w - text_w) // 2)  # center with left padding minimum
            cv2.putText(image, line, (x, y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
            y += line_height

        return image
    except Exception:
        # On any failure, return original image without overlay
        return image

def build_caption_from_objects(objects: list[str], activity: str | None = None) -> str:
    """Create a human-readable caption from detected object class names.

    Examples:
    ["person", "bicycle", "car", "person"] -> "Two persons and a bicycle and a car in the scene."
    """
    try:
        if not objects:
            return "An image."
        counts = Counter(objects)

        def article_and_plural(name: str, count: int) -> str:
            # crude pluralization: add 's' if count > 1
            plural = name if count == 1 else (name + 's')
            if count == 1:
                # choose a/an
                return ("an " if plural[0].lower() in "aeiou" else "a ") + plural
            else:
                return f"{count} {plural}"

        parts = [article_and_plural(name, cnt) for name, cnt in counts.most_common()]
        if len(parts) == 1:
            body = parts[0]
        elif len(parts) == 2:
            body = f"{parts[0]} and {parts[1]}"
        else:
            body = ", ".join(parts[:-1]) + f", and {parts[-1]}"
        if activity and activity.strip():
            return f"{activity} with {body} visible."
        return f"A scene containing {body}."
    except Exception:
        return "An image."

def infer_activity_from_objects(objects: list[str]) -> str | None:
    """Infer a simple activity sentence from detected objects using rules."""
    try:
        objs = [o.lower() for o in objects]
        s = set(objs)
        counts = Counter(objs)
        def has(x):
            return x in s
        if has("person") and has("bicycle"):
            return "A person riding a bicycle"
        if has("person") and has("skateboard"):
            return "A person riding a skateboard"
        if has("person") and has("surfboard"):
            return "A person surfing"
        if has("person") and has("tennis racket"):
            return "A person playing tennis"
        if has("person") and has("horse"):
            return "A person riding a horse"
        if has("person") and (has("skis") or has("snowboard")):
            return "A person skiing or snowboarding"
        if has("person") and has("kite"):
            return "A person flying a kite"
        if has("person") and (has("baseball bat") or has("baseball glove") or has("sports ball")):
            return "A person playing baseball"
        if has("person") and has("frisbee"):
            return "A person playing with a frisbee"
        if has("dog") and has("person"):
            return "A person walking a dog"
        if has("bus") or has("train"):
            return "Public transport in the scene"
        if has("car") and has("traffic light"):
            return "Vehicles waiting at a traffic light"
        # Group/formal/party scenarios
        if counts.get("person", 0) >= 3 and has("tie") and has("bottle"):
            return "People at a formal gathering with drinks"
        if counts.get("person", 0) >= 5 and has("bottle"):
            return "A crowd of people enjoying drinks"
        if counts.get("person", 0) >= 5:
            return "A crowd of people"
        return None
    except Exception:
        return None

def save_activity_annotation(image_path: str, objects: list[str], activity: str | None, caption: str) -> None:
    """Append an activity annotation row to dataset/activity_annotations.csv.
    Columns: image_path, objects_csv, activity, caption
    """
    try:
        dataset_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dataset')
        os.makedirs(dataset_dir, exist_ok=True)
        csv_path = os.path.join(dataset_dir, 'activity_annotations.csv')
        file_exists = os.path.exists(csv_path)
        with open(csv_path, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['image_path', 'objects_csv', 'activity', 'caption'])
            writer.writerow([image_path, ",".join(objects or []), activity or '', caption or ''])
    except Exception:
        # Do not raise; logging can be added if needed
        pass