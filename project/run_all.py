"""Convenience runner for the Handwritten Script project.

Run from the workspace root as:
    python project/run_all.py

This script validates the setup, creates sample data if needed,
trains the model, and runs the test suite.
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
REQUIREMENTS_FILE = PROJECT_DIR / 'requirements.txt'
WORKSPACE_ROOT = PROJECT_DIR.parent
VENV_PYTHON = WORKSPACE_ROOT / '.venv' / 'Scripts' / 'python.exe'


def get_python_executable():
    """Get the Python executable to use (venv if available, else system)."""
    if VENV_PYTHON.exists():
        return str(VENV_PYTHON)
    return sys.executable


def run_command(command, cwd=PROJECT_DIR):
    print(f"\n> {' '.join(command)}")
    result = subprocess.run(command, cwd=cwd)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def install_requirements():
    if not REQUIREMENTS_FILE.exists():
        raise FileNotFoundError(f"Requirements file not found: {REQUIREMENTS_FILE}")

    print('\n📦 Installing required packages...')
    run_command([get_python_executable(), '-m', 'pip', 'install', '-r', str(REQUIREMENTS_FILE)], cwd=PROJECT_DIR)


def validate_setup() -> bool:
    print('\n🔎 Validating project setup...')
    result = subprocess.run([get_python_executable(), 'validate_setup.py'], cwd=PROJECT_DIR)
    return result.returncode == 0


def has_dataset_images(dataset_dir: Path) -> bool:
    if not dataset_dir.exists():
        return False
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    for path in dataset_dir.rglob('*'):
        if path.is_file() and path.suffix.lower() in image_extensions:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description='Run project end-to-end quickly')
    parser.add_argument('--no-validate', action='store_true', help='Skip setup validation')
    parser.add_argument('--no-test', action='store_true', help='Skip test suite')
    parser.add_argument('--app', action='store_true', help='Run Streamlit app after training and testing')
    args = parser.parse_args()

    print('=' * 70)
    print('QUICK RUNNER FOR HANDWRITTEN VERIFICATION PROJECT')
    print('=' * 70)

    if not args.no_validate:
        if not validate_setup():
            print('\n⚠️  Validation failed. Installing required dependencies and retrying...')
            install_requirements()
            if not validate_setup():
                raise SystemExit('Validation failed after installing requirements.')

    dataset_dir = PROJECT_DIR / 'dataset'
    if not has_dataset_images(dataset_dir):
        print('\n⚠️  No dataset images found. Creating a sample dataset for quick verification...')
        run_command([get_python_executable(), 'create_sample_dataset.py'])
    else:
        print('\n✅ Dataset images detected. Skipping sample dataset creation.')

    print('\n✅ Starting training...')
    run_command([get_python_executable(), 'training/train.py'])

    if not args.no_test:
        print('\n✅ Starting test suite...')
        run_command([get_python_executable(), 'test_model.py'])
    else:
        print('\n⚠️  Test suite skipped by user request.')

    if args.app:
        print('\n✅ Launching Streamlit application...')
        run_command([get_python_executable(), '-m', 'streamlit', 'run', 'app/app.py'])
    else:
        print('\n✅ Quick run complete. To start the web app, run:')
        print('    streamlit run app/app.py')

    print('\n' + '=' * 70)
    print('RUNNER COMPLETE')
    print('=' * 70)


if __name__ == '__main__':
    main()
