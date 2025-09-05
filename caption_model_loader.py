import os
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model
from app.utils import load_image_tensor
from app.config import MAX_CAPTION_LENGTH, TOKENIZER_PATH, CAPTION_MODEL_WEIGHTS

# Load tokenizer from pickle file
def load_tokenizer(path=TOKENIZER_PATH):
    try:
        with open(path, 'rb') as f:
            tokenizer = pickle.load(f)
        return tokenizer
    except FileNotFoundError:
        print(f"Tokenizer not found at {path}. Please train the model first.")
        return None
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return None

# Load the trained captioning model
def load_caption_model(path=CAPTION_MODEL_WEIGHTS):
    try:
        return load_model(path)
    except FileNotFoundError:
        print(f"Caption model not found at {path}. Please train the model first.")
        return None
    except Exception as e:
        print(f"Error loading caption model: {e}")
        return None

# Extract features using InceptionV3
def extract_features(image_path):
    try:
        # Load InceptionV3 model
        model = InceptionV3(weights='imagenet')
        model_new = Model(model.input, model.layers[-2].output)
        
        # Load and preprocess image
        img = load_img(image_path, target_size=(299, 299))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        # Extract features
        feature = model_new.predict(img_array, verbose=0)
        return feature.flatten()
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

# Generate caption for an image using the model
def generate_caption(model, tokenizer, photo_features):
    if model is None or tokenizer is None:
        return None
    
    try:
        in_text = 'startseq'
        for _ in range(MAX_CAPTION_LENGTH):
            sequence = tokenizer.texts_to_sequences([in_text])[0]
            sequence = pad_sequences([sequence], maxlen=MAX_CAPTION_LENGTH)
            yhat = model.predict([photo_features.reshape(1, -1), sequence], verbose=0)
            yhat_index = np.argmax(yhat)
            word = None
            for word_candidate, index in tokenizer.word_index.items():
                if index == yhat_index:
                    word = word_candidate
                    break
            if word is None or word == 'endseq':
                break
            in_text += ' ' + word
        return in_text.replace('startseq', '').replace('endseq', '').strip()
    except Exception as e:
        print(f"Error generating caption: {e}")
        return None

# Load image and generate caption
def caption_from_image(model, tokenizer, image_path):
    try:
        # Extract features
        features = extract_features(image_path)
        if features is None:
            # Fallback if feature extraction fails
            return generate_fallback_caption(image_path)
        
        # Generate caption
        caption = generate_caption(model, tokenizer, features)
        # If generation failed or produced an error-like string, fallback
        if not caption or (isinstance(caption, str) and caption.strip().lower().startswith("error")):
            return generate_fallback_caption(image_path)
        return caption
    except Exception as e:
        print(f"Error in caption_from_image: {e}")
        # Final safety fallback
        return generate_fallback_caption(image_path)

# Fallback caption generation when model is not available
def generate_fallback_caption(image_path):
    """Generate a simple caption when the trained model is not available"""
    try:
        # Simple image analysis using OpenCV
        import cv2
        img = cv2.imread(image_path)
        if img is None:
            # Neutral fallback if image can't be read
            return "An image."
        # Return a neutral caption instead of color/dimension description
        return "An image."
    except Exception as e:
        # Neutral ultimate fallback
        return "An image."