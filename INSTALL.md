# 📦 Installation Guide

This guide will help you set up the Image Captioning and Segmentation project on your system.

## 🖥️ System Requirements

### Minimum Requirements
- **OS**: Windows 10/11, macOS 10.14+, or Ubuntu 18.04+
- **Python**: 3.7 or higher
- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB free space

### Recommended Requirements
- **OS**: Ubuntu 20.04+ or Windows 11
- **Python**: 3.8 or higher
- **RAM**: 16GB or more
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended)
- **Storage**: 5GB free space

## 🚀 Quick Installation

### Step 1: Clone or Download
```bash
# Option A: Clone from git (if available)
git clone <repository-url>
cd image_caption_segmentation_project

# Option B: Download and extract ZIP file
# Then navigate to the project directory
```

### Step 2: Automated Setup
```bash
# Run the automated setup script
python setup.py
```

The setup script will:
- ✅ Check Python version
- ✅ Install all dependencies
- ✅ Create necessary directories
- ✅ Train the caption model (optional)
- ✅ Run tests to verify installation

### Step 3: Start the Application
```bash
python app.py
```

Open your browser and go to: `http://localhost:5000`

## 🔧 Manual Installation

If the automated setup doesn't work, follow these manual steps:

### Step 1: Install Python Dependencies

```bash
# Install core requirements
pip install -r requirements.txt

# If you encounter issues with Detectron2, try:
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/index.html
```

### Step 2: Create Directories
```bash
mkdir -p app/static/output
mkdir -p dataset/coco
mkdir -p app/models
```

### Step 3: Train the Caption Model
```bash
python app/models/train_caption_model.py
```

### Step 4: Run Tests
```bash
python app/models/test_caption_and_segmentation.py
```

### Step 5: Start the Application
```bash
python app.py
```

## 🐛 Troubleshooting

### Common Issues and Solutions

#### 1. Detectron2 Installation Issues

**Problem**: `ModuleNotFoundError: No module named 'detectron2'`

**Solutions**:
```bash
# For Windows
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/index.html

# For Linux/Mac
pip install detectron2@git+https://github.com/facebookresearch/detectron2.git

# Alternative: Install from source
git clone https://github.com/facebookresearch/detectron2.git
cd detectron2
pip install -e .
```

#### 2. CUDA/GPU Issues

**Problem**: CUDA out of memory or GPU not detected

**Solutions**:
```bash
# Install CPU-only versions
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install tensorflow-cpu

# Or reduce memory usage in config.py
# Set USE_GPU = False
```

#### 3. TensorFlow Issues

**Problem**: TensorFlow installation fails

**Solutions**:
```bash
# Install specific version
pip install tensorflow==2.8.0

# Or use CPU version
pip install tensorflow-cpu==2.8.0
```

#### 4. Memory Issues

**Problem**: Out of memory errors

**Solutions**:
- Close other applications
- Reduce image size in `config.py`
- Use smaller batch sizes
- Install more RAM

#### 5. Port Already in Use

**Problem**: `Address already in use`

**Solutions**:
```bash
# Change port in app.py
app.run(debug=True, port=5001)  # Use different port

# Or kill existing process
# Windows: netstat -ano | findstr :5000
# Linux/Mac: lsof -i :5000
```

### Platform-Specific Instructions

#### Windows Installation

1. **Install Python**:
   - Download from https://python.org
   - Check "Add Python to PATH"
   - Install pip during installation

2. **Install Visual Studio Build Tools** (for Detectron2):
   - Download from Microsoft
   - Install C++ build tools

3. **Install CUDA** (optional):
   - Download from NVIDIA
   - Install compatible version

#### macOS Installation

1. **Install Homebrew**:
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

2. **Install Python**:
```bash
brew install python
```

3. **Install Xcode Command Line Tools**:
```bash
xcode-select --install
```

#### Ubuntu/Debian Installation

1. **Update system**:
```bash
sudo apt update && sudo apt upgrade
```

2. **Install Python dependencies**:
```bash
sudo apt install python3 python3-pip python3-venv
```

3. **Install system libraries**:
```bash
sudo apt install build-essential cmake libopencv-dev
```

## 🧪 Testing Your Installation

### Run the Demo
```bash
python demo.py
```

### Run Tests
```bash
python app/models/test_caption_and_segmentation.py
```

### Test Individual Components
```bash
# Test caption model
python -c "from app.models.caption_model_loader import load_caption_model; print('✅ Caption model works')"

# Test segmentation model
python -c "from app.segmentation import setup_detectron_model; print('✅ Segmentation model works')"

# Test Flask app
python -c "from app import create_app; print('✅ Flask app works')"
```

## 📊 Performance Optimization

### GPU Acceleration
```bash
# Install GPU versions
pip install tensorflow-gpu
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu116
```

### Memory Optimization
- Reduce `IMAGE_SIZE` in `config.py`
- Use smaller batch sizes
- Close unnecessary applications

### Speed Optimization
- Use SSD storage
- Increase RAM
- Use GPU if available

## 🔍 Verification Checklist

After installation, verify these items:

- [ ] Python 3.7+ installed
- [ ] All packages installed (`pip list`)
- [ ] Directories created
- [ ] Caption model trained
- [ ] Tests pass
- [ ] Flask app starts
- [ ] Web interface accessible
- [ ] Image upload works
- [ ] Caption generation works
- [ ] Segmentation works

## 📞 Getting Help

If you encounter issues:

1. **Check the troubleshooting section above**
2. **Run the test suite**: `python app/models/test_caption_and_segmentation.py`
3. **Check logs** for error messages
4. **Verify system requirements**
5. **Try the demo**: `python demo.py`

## 🎯 Next Steps

After successful installation:

1. **Explore the web interface**: Upload images and test functionality
2. **Customize settings**: Edit `app/config.py`
3. **Train on your data**: Modify training scripts
4. **Deploy**: Consider cloud deployment options
5. **Contribute**: Fork and improve the project

---

**Happy coding! 🚀** 