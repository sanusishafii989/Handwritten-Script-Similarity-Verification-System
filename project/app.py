"""
Quick Application Script
Convenience wrapper to run Streamlit app
Run with: streamlit run app.py
or: python app.py (recommended)
"""

import subprocess
import sys
import os

if __name__ == '__main__':
    # Change to app directory and run Streamlit
    app_dir = os.path.join(os.path.dirname(__file__), 'app')
    app_file = os.path.join(app_dir, 'app.py')
    
    print("Starting Handwritten Verification System...")
    print(f"Opening: {app_file}")
    print("\nApplication will open in your browser at: http://localhost:8501\n")
    
    subprocess.run([
        sys.executable, '-m', 'streamlit', 'run', app_file
    ])
