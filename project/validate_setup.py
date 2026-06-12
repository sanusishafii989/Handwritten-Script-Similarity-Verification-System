"""
Project Setup Validation Script
Verifies all components are properly installed and configured
"""

import sys
import os
from pathlib import Path

def check_python_version():
    """Check Python version"""
    print("\n📌 Checking Python version...")
    version = sys.version_info
    print(f"   Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("   ✅ Python version is compatible")
        return True
    else:
        print("   ❌ Python 3.8+ required")
        return False


def check_required_packages():
    """Check if required packages are installed"""
    print("\n📦 Checking required packages...")
    
    required_packages = {
        'tensorflow': 'TensorFlow',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'streamlit': 'Streamlit',
        'PIL': 'Pillow',
        'sklearn': 'Scikit-learn'
    }
    
    missing_packages = []
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - NOT INSTALLED")
            missing_packages.append(name)
    
    if missing_packages:
        print(f"\n   Missing packages: {', '.join(missing_packages)}")
        print(f"   Install with: pip install -r requirements.txt")
        return False
    
    return True


def check_directory_structure():
    """Check project directory structure"""
    print("\n📁 Checking directory structure...")
    
    required_dirs = [
        'app',
        'model',
        'utils',
        'training',
        'dataset',
        'logs',
        'saved_models'
    ]
    
    missing_dirs = []
    
    for dir_name in required_dirs:
        if os.path.isdir(dir_name):
            print(f"   ✅ {dir_name}/")
        else:
            print(f"   ❌ {dir_name}/ - NOT FOUND")
            missing_dirs.append(dir_name)
    
    if missing_dirs:
        print(f"\n   Missing directories: {', '.join(missing_dirs)}")
        print(f"   These will be created on first use.")
        # Return True as they can be created on use
    
    return True


def check_required_files():
    """Check for required Python files"""
    print("\n📄 Checking required files...")
    
    required_files = {
        'utils/image_preprocessing.py': 'Image preprocessing module',
        'utils/dataset_loader.py': 'Dataset loader module',
        'utils/pair_generator.py': 'Pair generator module',
        'model/siamese_model.py': 'Siamese model',
        'model/inference.py': 'Inference module',
        'training/trainer.py': 'Training pipeline',
        'training/train.py': 'Training script',
        'app/app.py': 'Web application',
        'requirements.txt': 'Dependencies',
        'README.md': 'Documentation'
    }
    
    missing_files = []
    
    for filepath, description in required_files.items():
        if os.path.isfile(filepath):
            print(f"   ✅ {filepath}")
        else:
            print(f"   ❌ {filepath} - NOT FOUND")
            missing_files.append(filepath)
    
    if missing_files:
        print(f"\n   Missing files: {', '.join(missing_files)}")
        return False
    
    return True


def check_dataset():
    """Check dataset structure"""
    print("\n📊 Checking dataset...")
    
    dataset_dir = 'dataset'
    
    if not os.path.isdir(dataset_dir):
        print(f"   ⚠️  {dataset_dir}/ not found (will be created)")
        return True
    
    persons = [d for d in os.listdir(dataset_dir) 
               if os.path.isdir(os.path.join(dataset_dir, d))]
    
    if not persons:
        print(f"   ⚠️  No persons found in {dataset_dir}/")
        print(f"      Please add person folders with handwriting samples")
        return True
    
    print(f"   ✅ Found {len(persons)} person(s):")
    
    total_images = 0
    for person in persons:
        person_dir = os.path.join(dataset_dir, person)
        images = [f for f in os.listdir(person_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        print(f"      - {person}: {len(images)} sample(s)")
        total_images += len(images)
    
    print(f"   Total images: {total_images}")
    
    if total_images < 10:
        print(f"   ⚠️  Recommend at least 10 samples for training")
    
    return True


def check_models():
    """Check for trained models"""
    print("\n🤖 Checking trained models...")
    
    models_dir = 'saved_models'
    
    if not os.path.isdir(models_dir):
        print(f"   ⚠️  {models_dir}/ not found (will be created)")
        return True
    
    models = [f for f in os.listdir(models_dir) if f.endswith('.h5')]
    
    if not models:
        print(f"   ⚠️  No trained models found")
        print(f"      Run: python training/train.py")
        return True
    
    print(f"   ✅ Found {len(models)} model(s):")
    for model in sorted(models):
        filepath = os.path.join(models_dir, model)
        size = os.path.getsize(filepath) / (1024 * 1024)  # Convert to MB
        print(f"      - {model} ({size:.2f} MB)")
    
    return True


def main():
    """Run all validation checks"""
    
    print("=" * 70)
    print("PROJECT SETUP VALIDATION")
    print("=" * 70)
    
    results = {
        'Python Version': check_python_version(),
        'Required Packages': check_required_packages(),
        'Directory Structure': check_directory_structure(),
        'Required Files': check_required_files(),
        'Dataset': check_dataset(),
        'Models': check_models()
    }
    
    print("\n" + "=" * 70)
    print("VALIDATION SUMMARY")
    print("=" * 70)
    
    critical_failures = sum(1 for k, v in results.items() 
                           if not v and k in ['Python Version', 'Required Files', 'Required Packages'])
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "⚠️  WARNING"
        print(f"{check:.<40} {status}")
    
    print("=" * 70)
    
    if critical_failures > 0:
        print("\n❌ SETUP INCOMPLETE - Critical issues found")
        print("\nTo fix:")
        print("  1. Install Python 3.8+")
        print("  2. Run: pip install -r requirements.txt")
        print("  3. Ensure all required files are present")
        return False
    else:
        print("\n✅ SETUP VALID - Project is ready!")
        print("\nNext steps:")
        print("  1. Add handwriting samples to dataset/")
        print("  2. Train model: python training/train.py")
        print("  3. Run web app: streamlit run app/app.py")
        return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
