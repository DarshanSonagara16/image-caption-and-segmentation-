import torch
import os


class FileNotFoundError:
    pass


def load_segmentation_model():
    model_path = os.path.join(os.path.dirname(__file__), 'segmentation_model.pth')
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Segmentation model not found at {model_path}")

    model = torch.load(model_path, map_location=torch.device('cpu'))  # or 'cuda' if available
    model.eval()
    return model
