import os
from datetime import timedelta

class Config:
    """Application configuration class"""
    
    # Flask settings
    SECRET_KEY = os.getenv('SECRET_KEY', 'your-secret-key-here')
    PERMANENT_SESSION_LIFETIME = timedelta(hours=24)
    
    # Database settings
    MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017/thadhesh-app')
    
    # File upload settings
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'uploads/audio')
    ALLOWED_AUDIO_EXTENSIONS = {'wav', 'mp3', 'ogg', 'webm', 'm4a'}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    
    # Admin credentials
    ADMIN_USERNAME = os.getenv('ADMIN_USERNAME', 'admin')
    ADMIN_PASSWORD = os.getenv('ADMIN_PASSWORD', 'me')
    
    # Sample services data
    SAMPLE_SERVICES = [
        "How can I find information about the Panchayath Raj Act?",
        "Can you explain the Municipality Act regarding property taxes?",
        "What are the functions of a Grama Panchayat as per the Panchayath Raj Act?",
        "What are the key duties of a Panchayat Secretary as per the Act?",
        "What are the functions and responsibilities of a Municipal Council?"
        
        
    ]
     # Ensure upload folder exists
    @staticmethod
    def init_app(app):
        upload_folder = app.config.get('UPLOAD_FOLDER', 'uploads/audio')
        os.makedirs(upload_folder, exist_ok=True)
        print(f"INFO: Upload folder ready: {upload_folder}")