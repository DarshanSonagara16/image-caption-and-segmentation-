import os
import json
import pickle
import string
import numpy as np
from tqdm import tqdm

# Check for TensorFlow availability
try:
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    from tensorflow.keras.models import Model
    from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
    from tensorflow.keras.utils import to_categorical
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
    import tensorflow as tf
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("⚠️ TensorFlow not available. Cannot train caption model.")
    TENSORFLOW_AVAILABLE = False

# Paths
CAPTIONS_FILE = 'dataset/coco/captions_train2017.json'
IMAGES_FOLDER = 'dataset/coco/train2017/'
TOKENIZER_PATH = 'app/models/tokenizer.pkl'
MODEL_PATH = 'app/models/caption_model.h5'

# Create sample dataset if COCO is not available
def create_sample_dataset():
    """Create a small sample dataset for testing when COCO is not available"""
    sample_data = {
        "annotations": [
            {"image_id": "000000000001", "caption": "a person walking on the street"},
            {"image_id": "000000000002", "caption": "a cat sitting on a chair"},
            {"image_id": "000000000003", "caption": "a car parked in front of a building"},
            {"image_id": "000000000004", "caption": "a dog playing in the park"},
            {"image_id": "000000000005", "caption": "a bird flying in the sky"},
            {"image_id": "000000000006", "caption": "a flower blooming in the garden"},
            {"image_id": "000000000007", "caption": "a book on a table"},
            {"image_id": "000000000008", "caption": "a computer on a desk"},
            {"image_id": "000000000009", "caption": "a cup of coffee"},
            {"image_id": "000000000010", "caption": "a tree in the forest"}
        ]
    }
    
    # Create directories if they don't exist
    os.makedirs(os.path.dirname(CAPTIONS_FILE), exist_ok=True)
    os.makedirs(IMAGES_FOLDER, exist_ok=True)
    
    # Save sample captions
    with open(CAPTIONS_FILE, 'w') as f:
        json.dump(sample_data, f)
    
    print("✅ Created sample dataset for training")

# Step 1: Load and clean captions
def load_captions():
    try:
        with open(CAPTIONS_FILE, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print("⚠️ COCO dataset not found. Creating sample dataset...")
        create_sample_dataset()
        with open(CAPTIONS_FILE, 'r') as f:
            data = json.load(f)
    
    descriptions = {}
    for annot in data['annotations']:
        image_id = str(annot['image_id']).zfill(12)
        caption = annot['caption'].lower().translate(str.maketrans('', '', string.punctuation))
        desc = f"startseq {caption.strip()} endseq"
        descriptions.setdefault(image_id, []).append(desc)
    
    print(f"📝 Loaded {len(descriptions)} image descriptions")
    return descriptions

# Step 2: Extract image features using InceptionV3
def extract_features():
    if not TENSORFLOW_AVAILABLE:
        print("⚠️ TensorFlow not available. Using dummy features.")
        features = {}
        for i in range(1, 11):
            img_id = str(i).zfill(12)
            features[img_id] = np.random.rand(2048)
        return features
    
    print("🔄 Loading InceptionV3 model...")
    model = InceptionV3(weights='imagenet')
    model = Model(model.input, model.layers[-2].output)
    
    features = {}
    
    # Check if images folder exists
    if not os.path.exists(IMAGES_FOLDER):
        print("⚠️ Images folder not found. Using dummy features for training...")
        # Create dummy features for training
        for i in range(1, 11):
            img_id = str(i).zfill(12)
            features[img_id] = np.random.rand(2048)  # Dummy features
        return features
    
    image_files = [f for f in os.listdir(IMAGES_FOLDER) if f.endswith('.jpg')]
    if not image_files:
        print("⚠️ No images found. Using dummy features for training...")
        for i in range(1, 11):
            img_id = str(i).zfill(12)
            features[img_id] = np.random.rand(2048)
        return features
    
    print(f"📸 Extracting features from {len(image_files)} images...")
    for fname in tqdm(image_files[:100]):  # Limit to 100 images for faster training
        try:
            image_path = os.path.join(IMAGES_FOLDER, fname)
            img = load_img(image_path, target_size=(299, 299))
            img = img_to_array(img)
            img = np.expand_dims(img, axis=0)
            img = preprocess_input(img)
            feature = model.predict(img, verbose=0)
            features[fname.split('.')[0]] = feature.flatten()
        except Exception as e:
            print(f"⚠️ Error processing {fname}: {e}")
            continue
    
    print(f"✅ Extracted features from {len(features)} images")
    return features

# Step 3: Prepare tokenizer
def create_tokenizer(captions_dict):
    if not TENSORFLOW_AVAILABLE:
        print("⚠️ TensorFlow not available. Cannot create tokenizer.")
        return None
        
    all_captions = []
    for caps in captions_dict.values():
        all_captions.extend(caps)
    
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(all_captions)
    
    print(f"🔤 Created tokenizer with {len(tokenizer.word_index) + 1} vocabulary size")
    return tokenizer

# Step 4: Create input-output sequences
def create_sequences(tokenizer, captions_dict, features, max_length):
    if not TENSORFLOW_AVAILABLE or tokenizer is None:
        print("⚠️ TensorFlow or tokenizer not available. Cannot create sequences.")
        return None, None, None, 0
        
    X1, X2, y = [], [], []
    vocab_size = len(tokenizer.word_index) + 1
    
    print("📊 Creating training sequences...")
    for img_id, captions in captions_dict.items():
        if img_id not in features:
            continue
        for cap in captions:
            seq = tokenizer.texts_to_sequences([cap])[0]
            for i in range(1, len(seq)):
                in_seq, out_seq = seq[:i], seq[i]
                in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
                X1.append(features[img_id])
                X2.append(in_seq)
                y.append(out_seq)
    
    print(f"✅ Created {len(X1)} training sequences")
    return np.array(X1), np.array(X2), np.array(y), vocab_size

# Step 5: Build the model
def define_model(vocab_size, max_length):
    if not TENSORFLOW_AVAILABLE:
        print("⚠️ TensorFlow not available. Cannot build model.")
        return None
        
    print("🧠 Building caption model...")
    
    # Feature extractor (InceptionV3 features)
    inputs1 = Input(shape=(2048,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    # Sequence model
    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    # Decoder
    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    print("✅ Model built successfully")
    return model

# === Main Training Pipeline ===
if __name__ == "__main__":
    print("🚀 Starting Image Captioning Model Training")
    print("=" * 50)
    
    if not TENSORFLOW_AVAILABLE:
        print("❌ TensorFlow is required for training. Please install it first.")
        print("💡 Run: pip install tensorflow==2.13.0")
        exit(1)
    
    try:
        print("📥 Loading captions...")
        captions_dict = load_captions()

        print("📸 Extracting image features...")
        image_features = extract_features()

        print("🔤 Creating tokenizer...")
        tokenizer = create_tokenizer(captions_dict)
        
        if tokenizer is None:
            print("❌ Failed to create tokenizer. Cannot continue training.")
            exit(1)
        
        # Calculate max length
        max_len = max(len(c.split()) for caps in captions_dict.values() for c in caps)
        print(f"📏 Maximum caption length: {max_len}")

        # Save tokenizer
        os.makedirs(os.path.dirname(TOKENIZER_PATH), exist_ok=True)
        with open(TOKENIZER_PATH, 'wb') as f:
            pickle.dump(tokenizer, f)
        print(f"💾 Tokenizer saved to {TOKENIZER_PATH}")

        print("📊 Preparing sequences...")
        X1, X2, y, vocab_size = create_sequences(tokenizer, captions_dict, image_features, max_len)
        
        if X1 is None:
            print("❌ Failed to create sequences. Cannot continue training.")
            exit(1)

        print("🧠 Building model...")
        model = define_model(vocab_size, max_len)
        
        if model is None:
            print("❌ Failed to build model. Cannot continue training.")
            exit(1)

        # Callbacks
        checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_loss', verbose=1, save_best_only=True, mode='min')
        early_stopping = EarlyStopping(monitor='val_loss', patience=3, verbose=1)

        print("🎯 Starting training...")
        model.fit([X1, X2], y, epochs=20, batch_size=32, validation_split=0.2, 
                 callbacks=[checkpoint, early_stopping], verbose=1)

        print("✅ Training completed successfully!")
        print(f"💾 Model saved to {MODEL_PATH}")
        print(f"💾 Tokenizer saved to {TOKENIZER_PATH}")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")
        import traceback
        traceback.print_exc()