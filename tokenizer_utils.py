import pickle

def save_tokenizer(tokenizer, filepath):
    with open(filepath, 'wb') as f:
        pickle.dump(tokenizer, f)

def load_tokenizer(filepath):
    with open(filepath, 'rb') as f:
        tokenizer = pickle.load(f)
    return tokenizer
