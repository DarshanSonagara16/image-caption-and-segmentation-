# Configuration and constants
import os

# Base path relative to this file
BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Dataset paths
COCO_CAPTIONS = os.path.join(BASE_DIR, '../dataset/coco/captions_train2017.json')
COCO_IMAGES = os.path.join(BASE_DIR, '../dataset/coco/train2017')

# Output directory for storing images
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'static/output')

# Model parameters
IMAGE_SIZE = (299, 299)       # InceptionV3 default input size
MAX_CAPTION_LENGTH = 40       # Limit for padded caption sequence

# Detectron2 parameters
DETECTRON_THRESHOLD = 0.5     # Confidence threshold
USE_GPU = True                # Toggle GPU usage

# Caption model save/load paths
CAPTION_MODEL_WEIGHTS = os.path.join(BASE_DIR, 'models/caption_model.h5')
TOKENIZER_PATH = os.path.join(BASE_DIR, 'models/tokenizer.pkl')

# Webcam and video settings
WEBCAM_INDEX = 0              # Default webcam
FRAME_SAVE_PATH = os.path.join(OUTPUT_FOLDER, 'frame.jpg')

# Flask settings
SECRET_KEY = 'supersecretkey'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Create necessary directories
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(os.path.dirname(CAPTION_MODEL_WEIGHTS), exist_ok=True)
os.makedirs(os.path.dirname(TOKENIZER_PATH), exist_ok=True)