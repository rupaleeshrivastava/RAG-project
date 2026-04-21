#!/usr/bin/env python3
"""
RAG Document Assistant - Startup Script
This script provides easy ways to run the application with different interfaces.
"""

import sys
import os
import argparse
import subprocess

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8 or higher is required")
        print(f"Current version: {sys.version}")
        sys.exit(1)
    print(f"✅ Python version: {sys.version}")

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'fastapi', 'uvicorn', 'streamlit', 'chromadb', 
        'sentence-transformers', 'openai', 'PyPDF2', 'python-docx'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nInstall with: pip install -r requirements.txt")
        return False
    
    print("✅ All required packages are installed")
    return True

def check_env_file():
    """Check if .env file exists and has required variables"""
    env_file = '.env'
    if not os.path.exists(env_file):
        print("⚠️  .env file not found")
        print("   Copy .env.example to .env and configure your settings")
        return False
    
    # Check for OpenAI API key
    with open(env_file, 'r') as f:
        content = f.read()
        if 'OPENAI_API_KEY=' in content and 'your_openai_api_key_here' not in content:
            print("✅ OpenAI API key configured")
        else:
            print("⚠️  OpenAI API key not configured")
            print("   Add your OpenAI API key to .env file")
    
    return True

def run_fastapi():
    """Run the FastAPI web server"""
    print("🚀 Starting FastAPI web server...")
    print("   Access the application at: http://localhost:8000")
    try:
        import uvicorn
        uvicorn.run("main:app", host="localhost", port=8000, reload=True)
    except KeyboardInterrupt:
        print("\n👋 Server stopped")
    except Exception as e:
        print(f"❌ Error starting server: {e}")

def run_streamlit():
    """Run the Streamlit interface"""
    print("🚀 Starting Streamlit interface...")
    try:
        import streamlit.web.cli as stcli
        sys.argv = ["streamlit", "run", "app.py"]
        stcli.main()
    except KeyboardInterrupt:
        print("\n👋 Streamlit app stopped")
    except Exception as e:
        print(f"❌ Error starting Streamlit: {e}")

def install_dependencies():
    """Install required dependencies"""
    print("📦 Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error installing dependencies: {e}")
        sys.exit(1)

def setup_environment():
    """Set up the environment"""
    print("⚙️  Setting up environment...")
    
    # Create necessary directories
    directories = ['uploads', 'chroma_db', 'static']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"   ✅ Created {directory}/ directory")
    
    # Copy .env.example if .env doesn't exist
    if not os.path.exists('.env') and os.path.exists('.env.example'):
        import shutil
        shutil.copy('.env.example', '.env')
        print("   ✅ Created .env file from template")
        print("   ⚠️  Please edit .env file and add your OpenAI API key")

def main():
    parser = argparse.ArgumentParser(description="RAG Document Assistant")
    parser.add_argument(
        'command', 
        choices=['setup', 'install', 'check', 'fastapi', 'streamlit'],
        help='Command to run'
    )
    parser.add_argument(
        '--skip-checks', 
        action='store_true',
        help='Skip dependency checks'
    )
    
    args = parser.parse_args()
    
    print("🤖 RAG Document Assistant")
    print("=" * 40)
    
    if args.command == 'check':
        check_python_version()
        check_dependencies()
        check_env_file()
        print("\n✅ System check complete")
    
    elif args.command == 'setup':
        setup_environment()
        print("\n✅ Setup complete")
        print("   Next steps:")
        print("   1. Edit .env file with your OpenAI API key")
        print("   2. Run 'python run.py install' to install dependencies")
        print("   3. Run 'python run.py fastapi' or 'python run.py streamlit' to start")
    
    elif args.command == 'install':
        install_dependencies()
    
    elif args.command in ['fastapi', 'streamlit']:
        if not args.skip_checks:
            print("🔍 Running system checks...")
            if not check_dependencies():
                sys.exit(1)
        
        if args.command == 'fastapi':
            run_fastapi()
        else:
            run_streamlit()
    
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
