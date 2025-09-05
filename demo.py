#!/usr/bin/env python3
"""
Demo script for Image Captioning and Segmentation Project
This script demonstrates the project functionality with sample data.
"""

import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

def create_demo_image():
    """Create a demo image for testing"""
    # Create a colorful demo image
    img = np.zeros((400, 600, 3), dtype=np.uint8)
    
    # Draw various shapes
    cv2.rectangle(img, (50, 50), (200, 150), (255, 0, 0), -1)  # Blue rectangle
    cv2.circle(img, (400, 100), 50, (0, 255, 0), -1)  # Green circle
    cv2.rectangle(img, (300, 200), (500, 300), (0, 0, 255), -1)  # Red rectangle
    cv2.circle(img, (150, 300), 40, (255, 255, 0), -1)  # Yellow circle
    
    # Add some text
    cv2.putText(img, "Demo Image", (50, 350), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    return img

def create_segmentation_demo(image):
    """Create a fake segmentation result"""
    # Create a copy of the image
    segmented = image.copy()
    
    # Add bounding boxes and masks
    boxes = [
        (50, 50, 200, 150, "Rectangle", (255, 0, 0)),
        (350, 50, 450, 150, "Circle", (0, 255, 0)),
        (300, 200, 500, 300, "Rectangle", (0, 0, 255)),
        (110, 260, 190, 340, "Circle", (255, 255, 0))
    ]
    
    for x1, y1, x2, y2, label, color in boxes:
        # Draw bounding box
        cv2.rectangle(segmented, (x1, y1), (x2, y2), color, 2)
        
        # Add label
        cv2.putText(segmented, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Add semi-transparent mask
        mask = np.zeros_like(segmented)
        cv2.rectangle(mask, (x1, y1), (x2, y2), color, -1)
        segmented = cv2.addWeighted(segmented, 0.7, mask, 0.3, 0)
    
    return segmented

def display_results(original, segmented, caption):
    """Display the results using matplotlib"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Original image
    axes[0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Segmented image
    axes[1].imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
    axes[1].set_title("Segmented Image", fontsize=14, fontweight='bold')
    axes[1].axis('off')
    
    # Add caption
    fig.suptitle(f"Generated Caption: {caption}", fontsize=16, fontweight='bold', y=0.95)
    
    plt.tight_layout()
    plt.show()

def demo_caption_generation():
    """Demo caption generation (simulated)"""
    captions = [
        "A colorful image containing various geometric shapes including rectangles and circles",
        "Multiple objects including blue rectangle, green circle, red rectangle, and yellow circle",
        "A demonstration image with different colored shapes arranged in a pattern",
        "Geometric shapes including rectangles and circles in various colors",
        "A test image showing different colored objects and shapes"
    ]
    
    import random
    return random.choice(captions)

def run_demo():
    """Run the complete demo"""
    print("🎬 Image Captioning & Segmentation Demo")
    print("=" * 50)
    
    # Create demo image
    print("📸 Creating demo image...")
    demo_img = create_demo_image()
    
    # Save demo image
    demo_path = "demo_image.jpg"
    cv2.imwrite(demo_path, demo_img)
    print(f"💾 Demo image saved to: {demo_path}")
    
    # Create segmentation demo
    print("🎯 Creating segmentation demo...")
    segmented_img = create_segmentation_demo(demo_img)
    
    # Save segmented image
    segmented_path = "demo_segmented.jpg"
    cv2.imwrite(segmented_path, segmented_img)
    print(f"💾 Segmented image saved to: {segmented_path}")
    
    # Generate caption
    print("🧠 Generating caption...")
    caption = demo_caption_generation()
    print(f"💬 Generated caption: {caption}")
    
    # Display results
    print("\n🖼️ Displaying results...")
    display_results(demo_img, segmented_img, caption)
    
    print("\n✅ Demo completed successfully!")
    print("\n📋 Demo Summary:")
    print(f"   📸 Original image: {demo_path}")
    print(f"   🎯 Segmented image: {segmented_path}")
    print(f"   💬 Caption: {caption}")
    
    # Cleanup
    cleanup_files = [demo_path, segmented_path]
    for file in cleanup_files:
        if os.path.exists(file):
            os.remove(file)
            print(f"🗑️ Cleaned up: {file}")

def show_project_info():
    """Show project information"""
    print("\n📚 Project Information")
    print("=" * 50)
    print("🖼️ Image Captioning and Segmentation Project")
    print("🧠 Features:")
    print("   • CNN + LSTM for image captioning")
    print("   • Detectron2 for object segmentation")
    print("   • Flask web interface")
    print("   • Real-time image processing")
    print("   • Motion detection capabilities")
    
    print("\n🚀 To run the full project:")
    print("   1. python setup.py")
    print("   2. python app.py")
    print("   3. Open http://localhost:5000")

if __name__ == "__main__":
    try:
        show_project_info()
        run_demo()
    except KeyboardInterrupt:
        print("\n⚠️ Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Error in demo: {e}")
        import traceback
        traceback.print_exc() 