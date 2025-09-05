# 🖼️ Image Captioning and Segmentation Project

A comprehensive Flask-based deep learning application that performs image captioning and object segmentation using state-of-the-art models.

## ✨ Features

- 🧠 **Image Captioning**: CNN + LSTM model for generating natural language descriptions
- 🎯 **Object Segmentation**: Detectron2 (Mask R-CNN) for precise object detection and segmentation
- 📷 **Live Camera**: Motion detection and automatic image capture
- 🌐 **Web Interface**: Modern, responsive Flask web application
- 📊 **Real-time Processing**: Upload images and get instant results
- 🎨 **Beautiful UI**: Modern design with smooth animations

## 🚀 Quick Start

### Option 1: Automated Setup (Recommended)

```bash
# Clone or download the project
cd image_caption_segmentation_project

# Run the automated setup
python setup.py
```

### Option 2: Manual Setup

```bash
# 1. Install requirements
pip install -r requirements.txt

# 2. Create necessary directories
mkdir -p app/static/output dataset/coco

# 3. Train the caption model
python app/models/train_caption_model.py

# 4. Run tests
python app/models/test_caption_and_segmentation.py

# 5. Start the application
python app.py
```

## 📁 Project Structure

```
image_caption_segmentation_project/
├── app/
│   ├── models/                    # Model training and loading
│   │   ├── train_caption_model.py
│   │   ├── caption_model_loader.py
│   │   ├── segmentation_model_loader.py
│   │   └── test_caption_and_segmentation.py
│   ├── static/
│   │   └── output/               # Processed images
│   ├── templates/
│   │   └── index.html            # Web interface
│   ├── captioning.py             # Caption model implementation
│   ├── segmentation.py           # Segmentation model
│   ├── video_stream.py           # Camera motion detection
│   ├── routes.py                 # Flask routes
│   ├── config.py                 # Configuration
│   └── utils.py                  # Utility functions
├── dataset/
│   └── coco/                    # Dataset directory
├── app.py                        # Main application entry
├── setup.py                      # Automated setup script
├── requirements.txt              # Python dependencies
└── README.md                    # This file
```

## 🧠 Model Architecture

### Image Captioning Model
- **Encoder**: InceptionV3 (pre-trained on ImageNet)
- **Decoder**: LSTM with attention mechanism
- **Training**: COCO dataset with custom captions
- **Output**: Natural language descriptions

### Segmentation Model
- **Framework**: Detectron2
- **Model**: Mask R-CNN (ResNet-50 + FPN)
- **Pre-trained**: COCO Instance Segmentation
- **Output**: Object masks and bounding boxes

## 🛠️ Installation Requirements

### System Requirements
- Python 3.7 or higher
- 8GB+ RAM (recommended)
- GPU support (optional, for faster processing)

### Python Dependencies
```
flask>=2.0.0
python-dotenv>=1.0.0  # For .env support
tensorflow>=2.8.0
torch>=1.9.0
detectron2
opencv-python>=4.5.0
numpy>=1.21.0
Pillow>=8.0.0
tqdm>=4.62.0
werkzeug>=2.0.0
```

## 📖 Usage Guide

### 1. Starting the Application

```bash
python app.py
```

If you have a `.env` file, it will be loaded automatically (requires python-dotenv).

Open your browser and navigate to: `http://localhost:5000`

### 2. Using the Web Interface

1. **Upload Image**: Click "Choose Image File" and select an image
2. **Process**: Click "Process Image" to run captioning and segmentation
3. **View Results**: 
   - Original image
   - Segmented image with object masks
   - Generated caption

### 3. Training the Caption Model

```bash
python app/models/train_caption_model.py
```

**Note**: The training script creates a sample dataset if COCO is not available.

### 4. Running Tests

```bash
python app/models/test_caption_and_segmentation.py
```

### 5. Camera Motion Detection

```bash
python app/video_stream.py
```

## 🔧 Configuration

Edit `app/config.py` to customize:

- Image processing parameters
- Model confidence thresholds
- File paths and directories
- Webcam settings

## 🧪 Testing

The project includes comprehensive tests:

```bash
# Run all tests
python app/models/test_caption_and_segmentation.py

# Test individual components
python -c "from app.models.caption_model_loader import load_caption_model; print('Caption model loaded successfully')"
python -c "from app.segmentation import setup_detectron_model; print('Segmentation model loaded successfully')"
```

## 🐛 Troubleshooting

### Common Issues

1. **Detectron2 Installation**
   ```bash
   # For Windows
   pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/index.html
   
   # For Linux/Mac
   pip install detectron2@git+https://github.com/facebookresearch/detectron2.git
   ```

2. **CUDA Issues**
   - Install CUDA-compatible PyTorch version
   - Check GPU compatibility

3. **Memory Issues**
   - Reduce batch size in training
   - Use smaller image sizes
   - Close other applications

4. **Model Loading Errors**
   - Ensure models are trained: `python app/models/train_caption_model.py`
   - Check file paths in `config.py`

### Error Messages

- **"Model not loaded"**: Train the caption model first, or fallback will be used (this is normal for first run)
- **"Detectron2 not found"**: Install Detectron2 properly, or fallback segmentation will be used (this is normal if you don't need advanced segmentation)
- **"CUDA out of memory"**: Reduce image size or use CPU
- **"favicon.ico 404"**: Add a favicon.ico to app/static/ to remove browser warning (optional)
- **"No .env support"**: Install python-dotenv if you want to use .env files

## 📊 Performance

### Model Performance
- **Caption Generation**: ~2-3 seconds per image
- **Segmentation**: ~1-2 seconds per image
- **Memory Usage**: ~4GB RAM (with GPU)

### Optimization Tips
- Use GPU for faster processing
- Reduce image resolution for faster inference
- Batch process multiple images

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **COCO Dataset**: Microsoft COCO for training data
- **Detectron2**: Facebook Research for segmentation models
- **TensorFlow/Keras**: For caption model implementation
- **Flask**: For web framework

## 📞 Support

If you encounter any issues:

1. Check the troubleshooting section
2. Run the test suite
3. Check the logs for error messages
4. Open an issue with detailed information

## 🎯 Future Enhancements

- [ ] Real-time video processing
- [ ] Multiple language support
- [ ] Advanced attention mechanisms
- [ ] Mobile app integration
- [ ] Cloud deployment support
- [ ] API endpoints for external use

---

**Made with ❤️ for the AI/ML community**