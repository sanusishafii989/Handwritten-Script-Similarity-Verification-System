import argparse
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.image_preprocessing import ImagePreprocessor
from model.inference import HandwritingVerifier


def find_best_model():
    root = Path(__file__).resolve().parent
    model_dir = root / 'saved_models'

    if not model_dir.exists():
        raise FileNotFoundError(f'Model directory not found: {model_dir}')

    model_files = list(model_dir.glob('*.h5'))
    if not model_files:
        raise FileNotFoundError('No saved .h5 models found in saved_models directory')

    best_models = [m for m in model_files if 'best_model' in m.name.lower()]
    if best_models:
        return max(best_models, key=lambda p: p.stat().st_ctime)

    return max(model_files, key=lambda p: p.stat().st_ctime)


def main():
    parser = argparse.ArgumentParser(description='Run the best-trained handwriting verification model')
    parser.add_argument('image1', type=str, help='Path to first handwriting image')
    parser.add_argument('image2', type=str, help='Path to second handwriting image')
    parser.add_argument('--threshold', type=float, default=0.5, help='Similarity threshold for SAME WRITER')
    args = parser.parse_args()

    model_path = find_best_model()
    print(f'Using model: {model_path}')

    preprocessor = ImagePreprocessor(target_size=128)
    verifier = HandwritingVerifier(str(model_path), preprocessor, similarity_threshold=args.threshold)

    result = verifier.verify(args.image1, args.image2)

    print('\nVerification Result:')
    print(f"  Prediction: {result['prediction']}")
    print(f"  Similarity Score: {result['similarity_score']:.4f}")
    print(f"  Similarity Percentage: {result['similarity_percentage']:.2f}%")
    print(f"  Confidence: {result['confidence']:.2f}%")
    print(f"  Threshold: {result['threshold']:.2f}")


if __name__ == '__main__':
    main()
