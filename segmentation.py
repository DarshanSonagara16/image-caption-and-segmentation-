# Segmentation model implementation using Detectron2
import cv2
import numpy as np
import os

# Initialize Detectron2 segmentation model
def setup_detectron_model():
    try:
        import torch
        from detectron2.engine import DefaultPredictor
        from detectron2.config import get_cfg
        from detectron2 import model_zoo
        
        cfg = get_cfg()
        cfg.merge_from_file(model_zoo.get_config_file(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"))
        cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5
        cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(
            "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml")
        cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        predictor = DefaultPredictor(cfg)
        print("✅ Detectron2 model loaded successfully")
        return predictor
    except ImportError:
        print("⚠️ Detectron2 not available. Using fallback segmentation.")
        return None
    except Exception as e:
        print(f"Error setting up Detectron2 model: {e}")
        return None

# Run segmentation on an image
def run_segmentation(image_path, predictor):
    try:
        if predictor is None:
            print("Warning: Predictor not initialized, using fallback segmentation")
            return create_fallback_segmentation(image_path)
            
        from detectron2.utils.visualizer import Visualizer
        from detectron2.data import MetadataCatalog
        
        image = cv2.imread(image_path)
        if image is None:
            print(f"Error: Could not read image at {image_path}")
            return None
            
        outputs = predictor(image)
        
        # Get the dataset metadata for visualization
        metadata = MetadataCatalog.get("coco_2017_val")
        
        # Create visualizer
        v = Visualizer(image[:, :, ::-1], metadata, scale=1.2)
        
        # Draw predictions
        instances = outputs["instances"].to("cpu")
        out = v.draw_instance_predictions(instances)
        
        # Convert back to BGR format
        segmented_img = out.get_image()[:, :, ::-1]
        return segmented_img
        
    except Exception as e:
        print(f"Error in segmentation: {e}")
        # Return fallback segmentation if Detectron2 fails
        return create_fallback_segmentation(image_path)

def detect_objects(image_path, predictor):
    """Return a list of detected COCO class names using Detectron2 predictor.
    If predictor is None or detection fails, return an empty list.
    """
    try:
        if predictor is None:
            return []

        from detectron2.data import MetadataCatalog
        image = cv2.imread(image_path)
        if image is None:
            return []
        outputs = predictor(image)
        instances = outputs.get("instances", None)
        if instances is None or len(instances) == 0:
            return []
        instances = instances.to("cpu")
        classes = instances.pred_classes.tolist() if hasattr(instances, 'pred_classes') else []
        metadata = MetadataCatalog.get("coco_2017_val")
        names = getattr(metadata, 'thing_classes', [])
        detected = [names[c] for c in classes if 0 <= c < len(names)]
        return detected
    except Exception as e:
        # On any error, return empty list
        return []

def create_fallback_segmentation(image_path):
    """Create a simple segmentation effect when Detectron2 is not available"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        
        # Create a copy for segmentation effect
        segmented = image.copy()
        
        # Simple edge detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Draw contours with different colors
        colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
        
        for i, contour in enumerate(contours[:5]):  # Limit to 5 largest contours
            if cv2.contourArea(contour) > 100:  # Only significant contours
                color = colors[i % len(colors)]
                cv2.drawContours(segmented, [contour], -1, color, 2)
                
                # Add bounding box
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(segmented, (x, y), (x + w, y + h), color, 2)
        
        # Add text indicating fallback mode
        cv2.putText(segmented, "Fallback Segmentation", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return segmented
        
    except Exception as e:
        print(f"Error in fallback segmentation: {e}")
        return cv2.imread(image_path)  # Return original image if all else fails