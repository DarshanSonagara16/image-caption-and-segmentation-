import os
import cv2
import uuid
from flask import Blueprint, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
import subprocess

from app.config import OUTPUT_FOLDER, ALLOWED_EXTENSIONS
from app.utils import allowed_file, draw_caption_on_image, build_caption_from_objects, infer_activity_from_objects, save_activity_annotation
from app.segmentation import setup_detectron_model, run_segmentation, detect_objects
from app.models.caption_model_loader import load_caption_model, load_tokenizer, caption_from_image, generate_fallback_caption

bp = Blueprint('main', __name__)

# Load models globally once
caption_model = None
tokenizer = None
predictor = None
using_fallback_model = False

def initialize_models():
    global caption_model, tokenizer, predictor, using_fallback_model
    try:
        print("🔄 Initializing models...")
        from app.config import CAPTION_MODEL_WEIGHTS, TOKENIZER_PATH
        import os
        # Check if model/tokenizer exist and are not empty
        def file_ok(path):
            return os.path.exists(path) and os.path.getsize(path) > 0
        if not (file_ok(CAPTION_MODEL_WEIGHTS) and file_ok(TOKENIZER_PATH)):
            print("⚠️ Model or tokenizer missing or empty. Auto-training a minimal model...")
            subprocess.run(['python', 'app/models/train_caption_model.py'], check=True)
        # Try to load caption model
        try:
            caption_model = load_caption_model()
        except Exception as e:
            print(f"❌ Error loading caption model: {e}")
            caption_model = None
        try:
            tokenizer = load_tokenizer()
        except Exception as e:
            print(f"❌ Error loading tokenizer: {e}")
            tokenizer = None
        using_fallback_model = (caption_model is None or tokenizer is None)
        if using_fallback_model:
            print("⚠️ Caption model not available or failed to load - will use fallback")
        else:
            print("✅ Caption model loaded successfully")
        # Try to load segmentation model
        predictor = setup_detectron_model()
        if predictor is not None:
            print("✅ Segmentation model loaded successfully")
        else:
            print("⚠️ Segmentation model not available - will use fallback")
        return True
    except Exception as e:
        print(f"Error initializing models: {e}")
        return False

@bp.route('/', methods=['GET', 'POST'])
def index():
    # Initialize models if not already done
    if caption_model is None and tokenizer is None and predictor is None:
        initialize_models()
    
    if request.method == 'POST':
        if 'image' not in request.files:
            flash('No file selected')
            return redirect(request.url)
        
        file = request.files['image']
        if file.filename == '':
            flash('No file selected')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            try:
                filename = secure_filename(file.filename)
                file_id = str(uuid.uuid4())
                save_path = os.path.join(OUTPUT_FOLDER, f"{file_id}_{filename}")
                file.save(save_path)

                # Run segmentation
                segmented_img = None
                segmented_path = save_path  # Default to original image
                
                if predictor is not None:
                    segmented_img = run_segmentation(save_path, predictor)
                    if segmented_img is not None:
                        segmented_path = os.path.join(OUTPUT_FOLDER, f"seg_{file_id}_{filename}")
                else:
                    # Use fallback segmentation
                    segmented_img = run_segmentation(save_path, None)
                    if segmented_img is not None:
                        segmented_path = os.path.join(OUTPUT_FOLDER, f"seg_{file_id}_{filename}")

                # Generate caption
                caption_result = ""
                if caption_model is not None and tokenizer is not None:
                    caption_result = caption_from_image(caption_model, tokenizer, save_path)
                else:
                    # Use fallback caption generation
                    caption_result = generate_fallback_caption(save_path)

                # If we have detections from Detectron2, enrich caption with objects/activity
                detected = []
                activity = None
                try:
                    detected = detect_objects(save_path, predictor)
                    if detected:
                        activity = infer_activity_from_objects(detected)
                        object_caption = build_caption_from_objects(detected, activity)
                        # Prefer object-based caption if model produced a weak generic fallback
                        if not caption_result or caption_result.strip().lower() in ("an image.", "caption generation not available."):
                            caption_result = object_caption
                        else:
                            # Append concise activity if not already included
                            if activity and activity.lower() not in caption_result.lower():
                                caption_result = f"{caption_result}. {activity}."
                except Exception:
                    pass

                # Overlay caption text onto the segmented image (or original if segmentation failed)
                try:
                    if segmented_img is not None:
                        base_img = segmented_img
                    else:
                        base_img = cv2.imread(save_path)
                        segmented_path = save_path  # write over original if no segmentation
                    img_with_caption = draw_caption_on_image(base_img, caption_result, font_scale=0.8, thickness=2)
                    cv2.imwrite(segmented_path, img_with_caption)
                except Exception as _e:
                    # If overlay fails, continue without blocking
                    pass

                # Save activity annotation to dataset CSV
                try:
                    save_activity_annotation(save_path, detected, activity, caption_result)
                except Exception:
                    pass

                return render_template('index.html',
                    uploaded_image=f"{file_id}_{filename}",
                    segmented_image=f"seg_{file_id}_{filename}" if segmented_img is not None else f"{file_id}_{filename}",
                    caption=caption_result,
                    models_loaded=caption_model is not None and tokenizer is not None and predictor is not None,
                    using_fallback_model=using_fallback_model)
            except Exception as e:
                flash(f'Error processing image: {str(e)}')
                return render_template('index.html', caption="", models_loaded=caption_model is not None and tokenizer is not None and predictor is not None, using_fallback_model=using_fallback_model)
        else:
            flash('Invalid file type. Please upload a valid image file.')
            return render_template('index.html', caption="", models_loaded=caption_model is not None and tokenizer is not None and predictor is not None, using_fallback_model=using_fallback_model)

    # For GET requests, ensure caption is always set
    return render_template('index.html', models_loaded=caption_model is not None and tokenizer is not None and predictor is not None, using_fallback_model=using_fallback_model, caption="")

@bp.route('/process_frame', methods=['POST'])
def process_frame():
    try:
        if 'frame' not in request.files:
            return jsonify({'error': 'No frame uploaded'}), 400
        file = request.files['frame']
        if file.filename == '':
            return jsonify({'error': 'No frame selected'}), 400
        # Save frame to a temporary location
        file_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        save_path = os.path.join(OUTPUT_FOLDER, f"{file_id}_{filename}")
        file.save(save_path)

        # Run segmentation
        segmented_img = None
        segmented_path = save_path  # Default to original image
        if predictor is not None:
            segmented_img = run_segmentation(save_path, predictor)
            if segmented_img is not None:
                segmented_path = os.path.join(OUTPUT_FOLDER, f"seg_{file_id}_{filename}")
        else:
            segmented_img = run_segmentation(save_path, None)
            if segmented_img is not None:
                segmented_path = os.path.join(OUTPUT_FOLDER, f"seg_{file_id}_{filename}")

        # Generate caption
        caption_result = "Caption generation not available."
        if caption_model is not None and tokenizer is not None:
            caption_result = caption_from_image(caption_model, tokenizer, save_path)
        else:
            caption_result = generate_fallback_caption(save_path)

        # Prefer/enrich caption with object/activity if detections are available
        detected = []
        activity = None
        try:
            detected = detect_objects(save_path, predictor)
            if detected:
                activity = infer_activity_from_objects(detected)
                object_caption = build_caption_from_objects(detected, activity)
                if not caption_result or caption_result.strip().lower() in ("an image.", "caption generation not available."):
                    caption_result = object_caption
                else:
                    if activity and activity.lower() not in caption_result.lower():
                        caption_result = f"{caption_result}. {activity}."
        except Exception:
            pass

        # Overlay caption text on the segmented image (or original if segmentation failed)
        try:
            if segmented_img is not None:
                base_img = segmented_img
            else:
                base_img = cv2.imread(save_path)
                segmented_path = save_path
            img_with_caption = draw_caption_on_image(base_img, caption_result, font_scale=0.8, thickness=2)
            cv2.imwrite(segmented_path, img_with_caption)
        except Exception as _e:
            pass

        # Save activity annotation to dataset CSV
        try:
            save_activity_annotation(save_path, detected, activity, caption_result)
        except Exception:
            pass

        # Return result as JSON (paths are relative to static/output)
        return jsonify({
            'uploaded_image': f"{file_id}_{filename}",
            'segmented_image': f"seg_{file_id}_{filename}" if segmented_img is not None else f"{file_id}_{filename}",
            'caption': caption_result
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500