# Flask app initialization

from flask import Flask
import os
from .routes import bp

def create_app():
    """Create and configure the Flask application"""
    app = Flask(__name__)
    app.secret_key = "supersecretkey"
    
    # Register blueprints
    app.register_blueprint(bp)
    
    # Ensure output directory exists
    os.makedirs("app/static/output", exist_ok=True)
    
    return app