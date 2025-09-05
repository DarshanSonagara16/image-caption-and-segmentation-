# Image captioning model implementation
import os
import json
import string
import numpy as np
from tqdm import tqdm
import tensorflow as tf
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

# 1. Load and clean captions
def load_captions(annotation_file):
    with open(annotation_file, 'r') as f:
        data = json.load(f)
    captions_dict = {}
    for annot in data['annotations']:
        image_id = str(annot['image_id']).zfill(12)
        caption = annot['caption'].lower().translate(str.maketrans('', '', string.punctuation))
        caption = "startseq " + caption + " endseq"
        if image_id not in captions_dict:
            captions_dict[image_id] = []
        captions_dict[image_id].append(caption)
    return captions_dict

# 2. Load images and extract features using InceptionV3
def extract_image_features(directory):
    model = InceptionV3(weights='imagenet')
    model_new = Model(model.input, model.layers[-2].output)
    features = {}
    for img_name in tqdm(os.listdir(directory)):
        if not img_name.endswith(".jpg"): continue
        img_path = os.path.join(directory, img_name)
        img = load_img(img_path, target_size=(299, 299))
        img_array = img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        feature = model_new.predict(img_array, verbose=0)
        img_id = img_name.split('.')[0]
        features[img_id] = feature.flatten()
    return features

# 3. Tokenizer for text
def create_tokenizer(captions_dict):
    all_captions = []
    for caps in captions_dict.values():
        all_captions.extend(caps)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(all_captions)
    return tokenizer

# 4. Create sequences
def create_sequences(tokenizer, max_length, captions_dict, features):
    X1, X2, y = [], [], []
    vocab_size = len(tokenizer.word_index) + 1
    for img_id, caps in captions_dict.items():
        if img_id not in features:
            continue
        for cap in caps:
            seq = tokenizer.texts_to_sequences([cap])[0]
            for i in range(1, len(seq)):
                in_seq, out_seq = seq[:i], seq[i]
                in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
                out_seq = tf.keras.utils.to_categorical([out_seq], num_classes=vocab_size)[0]
                X1.append(features[img_id])
                X2.append(in_seq)
                y.append(out_seq)
    return np.array(X1), np.array(X2), np.array(y)

# 5. Define the model
def define_model(vocab_size, max_length):
    inputs1 = Input(shape=(2048,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    decoder1 = tf.keras.layers.add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model