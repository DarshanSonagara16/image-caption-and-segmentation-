#!/usr/bin/env python3
"""
Setup script for Image Captioning and Segmentation Project
This script helps users set up the project environment and train models.
"""

import os
import sys
import subprocess
import importlib.util
from setuptools import setup, find_packages

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 7):
        print("[ERROR] Python 3.7 or higher is required")
        return False
    print(f"[OK] Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True

def check_pip():
    """Check if pip is available"""
    try:
        import pip
        print("[OK] pip is available")
        return True
    except ImportError:
        print("[ERROR] pip is not available")
        return False

def install_requirements():
    """Install required packages"""
    print("\n[INFO] Installing required packages...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("[OK] Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error installing requirements: {e}")
        return False

def check_tensorflow():
    """Check if TensorFlow is properly installed"""
    try:
        import tensorflow as tf
        print(f"[OK] TensorFlow {tf.__version__} is installed")
        return True
    except ImportError:
        print("[ERROR] TensorFlow is not installed")
        return False

def check_detectron2():
    """Check if Detectron2 is properly installed"""
    try:
        import detectron2
        print(f"[OK] Detectron2 is installed")
        return True
    except ImportError:
        print("[WARN] Detectron2 is not installed")
        print("[INFO] Installing Detectron2...")
        try:
            # Try different installation methods
            try:
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", 
                    "detectron2@git+https://github.com/facebookresearch/detectron2.git"
                ])
                print("[OK] Detectron2 installed successfully")
                return True
            except subprocess.CalledProcessError:
                # Try alternative installation
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", 
                    "detectron2", "-f", "https://dl.fbaipublicfiles.com/detectron2/wheels/index.html"
                ])
                print("[OK] Detectron2 installed successfully")
                return True
        except subprocess.CalledProcessError:
            print("[ERROR] Failed to install Detectron2")
            print("[INFO] Please install manually: pip install detectron2")
            return False

def check_python_dotenv():
    """Check if python-dotenv is installed"""
    try:
        import dotenv
        print("[OK] python-dotenv is installed (for .env support)")
        return True
    except ImportError:
        print("[WARN] python-dotenv is not installed. Installing...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "python-dotenv"])
            print("[OK] python-dotenv installed successfully")
            return True
        except subprocess.CalledProcessError:
            print("[ERROR] Failed to install python-dotenv. .env support will be unavailable.")
            return False

def create_directories():
    """Create necessary directories"""
    print("\n[INFO] Creating directories...")
    directories = [
        "app/static/output",
        "dataset/coco",
        "app/models",
        "app/static/css",
        "app/static/js",
        "app/static/images"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"[OK] Created: {directory}")

def train_caption_model():
    """Train the caption model"""
    print("\n[INFO] Training caption model...")
    try:
        subprocess.check_call([sys.executable, "app/models/train_caption_model_full.py"])
        print("[OK] Caption model training completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error training caption model: {e}")
        return False

def run_tests():
    """Run the test suite"""
    print("\n[INFO] Running tests...")
    try:
        subprocess.check_call([sys.executable, "app/models/test_caption_and_segmentation.py"])
        print("[OK] Tests completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Error running tests: {e}")
        return False

def check_additional_dependencies():
    """Check additional dependencies"""
    print("\n[INFO] Checking additional dependencies...")
    
    dependencies = [
        ("opencv-python", "cv2"),
        ("Pillow", "PIL"),
        ("numpy", "numpy"),
        ("matplotlib", "matplotlib"),
        ("tqdm", "tqdm"),
        ("requests", "requests"),
        ("scikit-image", "skimage"),
        ("scipy", "scipy")
    ]
    
    missing_deps = []
    for package, import_name in dependencies:
        try:
            __import__(import_name)
            print(f"[OK] {package} is available")
        except ImportError:
            print(f"[WARN] {package} is not available")
            missing_deps.append(package)
    
    if missing_deps:
        print(f"\n[WARN] Missing dependencies: {', '.join(missing_deps)}")
        print("[INFO] Some features may not work properly")
        return False
    else:
        print("[OK] All additional dependencies are available")
        return True

def main():
    """Main setup function"""
    print("[INFO] Image Captioning & Segmentation Project Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return False
    
    # Check pip
    if not check_pip():
        return False
    
    # Install requirements
    if not install_requirements():
        return False
    
    # Check python-dotenv
    check_python_dotenv()
    
    # Check additional dependencies
    check_additional_dependencies()
    
    # Check TensorFlow
    if not check_tensorflow():
        print("[WARN] TensorFlow not available - caption model will use fallback")
    
    # Check Detectron2
    if not check_detectron2():
        print("[WARN] Detectron2 not available - segmentation will use fallback (this is not an error, fallback is supported)")
    
    # Create directories
    create_directories()
    
    # Favicon tip
    static_favicon = os.path.join("app", "static", "favicon.ico")
    if not os.path.exists(static_favicon):
        print("[WARN] favicon.ico not found in static/. Browsers may show a 404 for favicon requests. Add a favicon.ico to app/static/ to remove this warning.")
    
    # Train caption model
    print("\n[INFO] Do you want to train the caption model now? (y/n): ", end="")
    response = input().lower().strip()
    
    if response in ['y', 'yes']:
        if not train_caption_model():
            print("[WARN] Caption model training failed, but you can continue with setup")
    
    # Run tests
    print("\n[INFO] Do you want to run tests? (y/n): ", end="")
    response = input().lower().strip()
    
    if response in ['y', 'yes']:
        run_tests()
    
    print("\n[OK] Setup completed!")
    print("\n[INFO] Next steps:")
    print("   1. Run the application: python app.py")
    print("   2. Open your browser and go to: http://localhost:5000")
    print("   3. Upload an image to test the system")
    
    print("\n[INFO] Additional options:")
    print("   - Train caption model: python app/models/train_caption_model.py")
    print("   - Run tests: python app/models/test_caption_and_segmentation.py")
    print("   - Start video stream: python app/video_stream.py")
    
    print("\n[INFO] Troubleshooting:")
    print("   - If models fail to load, fallback functionality will be used (this is normal unless you want advanced features)")
    print("   - Install Detectron2 manually if needed (see README)")
    print("   - Check the logs for detailed error messages")
    print("   - Add favicon.ico to app/static/ to remove browser favicon 404 warnings")
    
    return True

if __name__ == "__main__":
    try:
        success = main()
        if success:
            print("\n[OK] Setup completed successfully!")
        else:
            print("\n[ERROR] Setup failed. Please check the errors above.")
    except KeyboardInterrupt:
        print("\n[WARN] Setup interrupted by user.")
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}") 