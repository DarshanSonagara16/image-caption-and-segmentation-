#!/usr/bin/env python3
"""
Test script for Image Captioning and Segmentation Project
This script tests all components of the project.
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image

# Add the project root to Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

def test_imports():
    """Test if all required modules can be imported"""
    print("🧪 Testing imports...")
    
    # Test basic imports
    try:
        import flask
        print("✅ Flask imported successfully")
    except ImportError:
        print("❌ Flask import failed")
        return False
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError:
        print("❌ OpenCV import failed")
        return False
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError:
        print("❌ NumPy import failed")
        return False
    
    # Test TensorFlow
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__} imported successfully")
    except ImportError:
        print("⚠️ TensorFlow not available - caption model will use fallback")
    
    # Test PyTorch and Detectron2
    try:
        import torch
        print(f"✅ PyTorch {torch.__version__} imported successfully")
    except ImportError:
        print("⚠️ PyTorch not available")
    
    try:
        import detectron2
        print("✅ Detectron2 imported successfully")
    except ImportError:
        print("⚠️ Detectron2 not available - segmentation will use fallback")
    
    return True

def test_app_imports():
    """Test if app modules can be imported"""
    print("\n🧪 Testing app imports...")
    
    try:
        from app.config import OUTPUT_FOLDER, ALLOWED_EXTENSIONS
        print("✅ App config imported successfully")
    except ImportError as e:
        print(f"❌ App config import failed: {e}")
        return False
    
    try:
        from app.utils import allowed_file
        print("✅ App utils imported successfully")
    except ImportError as e:
        print(f"❌ App utils import failed: {e}")
        return False
    
    try:
        from app.segmentation import setup_detectron_model, run_segmentation
        print("✅ App segmentation imported successfully")
    except ImportError as e:
        print(f"❌ App segmentation import failed: {e}")
        return False
    
    try:
        from app.models.caption_model_loader import load_caption_model, load_tokenizer, generate_fallback_caption
        print("✅ App caption model loader imported successfully")
    except ImportError as e:
        print(f"❌ App caption model loader import failed: {e}")
        return False
    
    return True

def test_directories():
    """Test if required directories exist and are writable"""
    print("\n🧪 Testing directories...")
    
    directories = [
        "app/static/output",
        "app/models",
        "dataset/coco"
    ]
    
    for directory in directories:
        if os.path.exists(directory):
            print(f"✅ Directory exists: {directory}")
        else:
            print(f"⚠️ Directory missing: {directory}")
            try:
                os.makedirs(directory, exist_ok=True)
                print(f"✅ Created directory: {directory}")
            except Exception as e:
                print(f"❌ Failed to create directory {directory}: {e}")
                return False
    
    return True

def create_test_image():
    """Create a test image for testing"""
    print("\n🧪 Creating test image...")
    
    # Create a simple test image
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    
    # Draw some shapes
    cv2.rectangle(img, (50, 50), (150, 150), (255, 0, 0), -1)  # Blue rectangle
    cv2.circle(img, (300, 100), 50, (0, 255, 0), -1)  # Green circle
    cv2.rectangle(img, (200, 200), (350, 250), (0, 0, 255), -1)  # Red rectangle
    
    # Add text
    cv2.putText(img, "Test Image", (50, 280), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    # Save the image
    test_image_path = "app/static/output/test_image.jpg"
    cv2.imwrite(test_image_path, img)
    print(f"✅ Test image created: {test_image_path}")
    
    return test_image_path

def test_segmentation():
    """Test segmentation functionality"""
    print("\n🧪 Testing segmentation...")
    
    try:
        from app.segmentation import setup_detectron_model, run_segmentation
        
        # Create test image
        test_image_path = create_test_image()
        
        # Test segmentation
        predictor = setup_detectron_model()
        if predictor is not None:
            print("✅ Detectron2 model loaded successfully")
        else:
            print("⚠️ Detectron2 not available, using fallback")
        
        # Run segmentation
        segmented_img = run_segmentation(test_image_path, predictor)
        if segmented_img is not None:
            # Save segmented image
            segmented_path = "app/static/output/test_segmented.jpg"
            cv2.imwrite(segmented_path, segmented_img)
            print(f"✅ Segmentation completed: {segmented_path}")
            return True
        else:
            print("❌ Segmentation failed")
            return False
            
    except Exception as e:
        print(f"❌ Segmentation test failed: {e}")
        return False

def test_caption_generation():
    """Test caption generation functionality"""
    print("\n🧪 Testing caption generation...")
    
    try:
        from app.models.caption_model_loader import load_caption_model, load_tokenizer, generate_fallback_caption
        
        # Create test image
        test_image_path = create_test_image()
        
        # Try to load trained model
        caption_model = load_caption_model()
        tokenizer = load_tokenizer()
        
        if caption_model is not None and tokenizer is not None:
            print("✅ Trained caption model loaded successfully")
            # Test with trained model
            from app.models.caption_model_loader import caption_from_image
            caption = caption_from_image(caption_model, tokenizer, test_image_path)
            print(f"✅ Caption generated: {caption}")
        else:
            print("⚠️ Trained model not available, using fallback")
            # Test fallback caption generation
            caption = generate_fallback_caption(test_image_path)
            print(f"✅ Fallback caption generated: {caption}")
        
        return True
        
    except Exception as e:
        print(f"❌ Caption generation test failed: {e}")
        return False

def test_flask_app():
    """Test Flask app creation"""
    print("\n🧪 Testing Flask app...")
    
    try:
        from app import create_app
        app = create_app()
        print("✅ Flask app created successfully")
        
        # Test basic route
        with app.test_client() as client:
            response = client.get('/')
            if response.status_code == 200:
                print("✅ Flask route '/' works correctly")
                return True
            else:
                print(f"❌ Flask route '/' returned status {response.status_code}")
                return False
                
    except Exception as e:
        print(f"❌ Flask app test failed: {e}")
        return False

def test_file_upload():
    """Test file upload functionality"""
    print("\n🧪 Testing file upload...")
    
    try:
        from app.utils import allowed_file
        
        # Test allowed file extensions
        test_files = [
            ("test.jpg", True),
            ("test.jpeg", True),
            ("test.png", True),
            ("test.gif", False),
            ("test.txt", False),
            ("test.pdf", False)
        ]
        
        for filename, expected in test_files:
            result = allowed_file(filename)
            if result == expected:
                print(f"✅ File validation correct for {filename}")
            else:
                print(f"❌ File validation failed for {filename}")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ File upload test failed: {e}")
        return False

def run_all_tests():
    """Run all tests"""
    print("🚀 Starting Image Captioning & Segmentation Project Tests")
    print("=" * 60)
    
    tests = [
        ("Import Tests", test_imports),
        ("App Import Tests", test_app_imports),
        ("Directory Tests", test_directories),
        ("Segmentation Tests", test_segmentation),
        ("Caption Generation Tests", test_caption_generation),
        ("Flask App Tests", test_flask_app),
        ("File Upload Tests", test_file_upload)
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} FAILED with exception: {e}")
    
    print(f"\n{'='*60}")
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The project is ready to run.")
        print("\n🚀 To start the application:")
        print("   python app.py")
        print("   Then open http://localhost:5000 in your browser")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        print("\n💡 Common solutions:")
        print("   1. Install missing dependencies: pip install -r requirements.txt")
        print("   2. Train the caption model: python app/models/train_caption_model.py")
        print("   3. Install Detectron2 for better segmentation")
    
    return passed == total

if __name__ == "__main__":
    try:
        success = run_all_tests()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n⚠️ Tests interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error during testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)