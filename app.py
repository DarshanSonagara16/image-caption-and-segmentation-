# Main Flask app entry point
from app import create_app
import os

if __name__ == "__main__":
    app = create_app()
    
    print("🚀 Starting Image Captioning & Segmentation Web App")
    print("=" * 50)
    print("📱 Open your browser and go to: http://localhost:8080")
    print("💡 Upload an image to test the system")
    print("🛑 Press Ctrl+C to stop the server")
    print("=" * 50)
    
    try:
        app.run(debug=True, host='0.0.0.0', port=8080)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")
