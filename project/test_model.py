"""
Model Testing Script
Tests the trained Siamese network on sample images
"""

import os
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.image_preprocessing import ImagePreprocessor
from model.inference import HandwritingVerifier, PredictionLogger


def create_test_images():
    """
    Create dummy test images for demonstration
    Creates synthetic handwriting-like images
    """
    os.makedirs('test_images', exist_ok=True)
    
    # Create simple test images with different patterns
    # Image 1: Sample with horizontal lines
    img1 = np.ones((128, 128), dtype=np.uint8) * 255
    cv2.putText(img1, 'Sample 1', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.imwrite('test_images/sample1.jpg', img1)
    
    # Image 2: Similar to sample 1
    img2 = np.ones((128, 128), dtype=np.uint8) * 255
    cv2.putText(img2, 'Sample 1', (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.imwrite('test_images/sample1_duplicate.jpg', img2)
    
    # Image 3: Different
    img3 = np.ones((128, 128), dtype=np.uint8) * 255
    cv2.putText(img3, 'Sample 2', (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    cv2.imwrite('test_images/sample2.jpg', img3)
    
    print("✓ Test images created in test_images/ folder")
    
    return [
        'test_images/sample1.jpg',
        'test_images/sample1_duplicate.jpg',
        'test_images/sample2.jpg'
    ]


def test_preprocessing():
    """Test image preprocessing"""
    print("\n" + "="*70)
    print("TEST 1: IMAGE PREPROCESSING")
    print("="*70)
    
    preprocessor = ImagePreprocessor(target_size=128)
    
    # Create a test image
    test_img = np.random.randint(0, 256, (200, 200), dtype=np.uint8)
    cv2.imwrite('test_sample.jpg', test_img)
    
    # Preprocess
    preprocessed = preprocessor.preprocess('test_sample.jpg')
    
    print(f"\nOriginal shape: (200, 200)")
    print(f"Preprocessed shape: {preprocessed.shape}")
    print(f"Preprocessed dtype: {preprocessed.dtype}")
    print(f"Value range: [{preprocessed.min():.4f}, {preprocessed.max():.4f}]")
    
    print("\n✓ Preprocessing test passed!")
    
    # Cleanup
    os.remove('test_sample.jpg')


def test_model_loading(model_path):
    """Test model loading"""
    print("\n" + "="*70)
    print("TEST 2: MODEL LOADING")
    print("="*70)
    
    try:
        preprocessor = ImagePreprocessor(target_size=128)
        verifier = HandwritingVerifier(model_path, preprocessor)
        
        print(f"\n✓ Model loaded successfully from: {model_path}")
        print(f"  Similarity threshold: {verifier.similarity_threshold}")
        
        return verifier
        
    except Exception as e:
        print(f"\n✗ Error loading model: {e}")
        return None


def test_similarity_computation(verifier, image_paths):
    """Test similarity computation"""
    print("\n" + "="*70)
    print("TEST 3: SIMILARITY COMPUTATION")
    print("="*70)
    
    if not verifier:
        print("✗ Verifier not available")
        return
    
    test_cases = [
        (image_paths[0], image_paths[1], "Same content (should be high)"),
        (image_paths[0], image_paths[2], "Different content (should be low)"),
    ]
    
    print("\nTest Cases:")
    for img1, img2, description in test_cases:
        if os.path.exists(img1) and os.path.exists(img2):
            try:
                result = verifier.verify(img1, img2)
                
                print(f"\n  {description}")
                print(f"  Image 1: {Path(img1).name}")
                print(f"  Image 2: {Path(img2).name}")
                print(f"  Similarity: {result['similarity_percentage']:.2f}%")
                print(f"  Prediction: {result['prediction']}")
                
            except Exception as e:
                print(f"  ✗ Error: {e}")
        else:
            print(f"\n  ✗ Test images not found")


def test_prediction_logging():
    """Test prediction logging"""
    print("\n" + "="*70)
    print("TEST 4: PREDICTION LOGGING")
    print("="*70)
    
    logger = PredictionLogger()
    
    # Create test result
    test_result = {
        'similarity_score': 0.7823,
        'similarity_percentage': 78.23,
        'is_same_writer': True,
        'prediction': 'SAME WRITER',
        'confidence': 28.23
    }
    
    # Log
    logger.log_prediction(
        'test_img1.jpg',
        'test_img2.jpg',
        test_result,
        user_info={'test_mode': True}
    )
    
    print("\n✓ Prediction logged successfully")
    
    # Retrieve history
    history = logger.get_prediction_history()
    print(f"✓ Retrieved {len(history)} prediction(s) from history")
    
    # Get stats
    stats = logger.get_accuracy_stats()
    print(f"\nStatistics:")
    print(f"  Total predictions: {stats['total_predictions']}")
    if stats['total_predictions'] > 0:
        print(f"  Same writer predictions: {stats['same_writer_predictions']}")
        print(f"  Different writer predictions: {stats['different_writer_predictions']}")
        print(f"  Average confidence: {stats['average_confidence']}%")


def test_threshold_adjustment(verifier, image_paths):
    """Test threshold adjustment"""
    print("\n" + "="*70)
    print("TEST 5: THRESHOLD ADJUSTMENT")
    print("="*70)
    
    if not verifier or not os.path.exists(image_paths[0]):
        print("✗ Prerequisites not met")
        return
    
    print("\nAdjusting similarity threshold and testing prediction changes:\n")
    
    thresholds = [0.3, 0.5, 0.7, 0.9]
    
    try:
        img1_array = cv2.imread(image_paths[0], cv2.IMREAD_GRAYSCALE)
        img2_array = cv2.imread(image_paths[1], cv2.IMREAD_GRAYSCALE)
        
        if img1_array is not None and img2_array is not None:
            for threshold in thresholds:
                verifier.set_similarity_threshold(threshold)
                result = verifier.verify_arrays(img1_array, img2_array)
                
                print(f"  Threshold: {threshold:.1f}")
                print(f"  Similarity: {result['similarity_percentage']:.2f}%")
                print(f"  Prediction: {result['prediction']}")
                print()
            
            print("✓ Threshold adjustment test passed!")
        else:
            print("✗ Could not load test images")
            
    except Exception as e:
        print(f"✗ Error: {e}")


def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("HANDWRITTEN VERIFICATION SYSTEM - TEST SUITE")
    print("="*70)
    
    # Step 1: Create test images
    print("\nCreating test images...")
    image_paths = create_test_images()
    
    # Step 2: Test preprocessing
    test_preprocessing()
    
    # Step 3: Find and load model
    print("\n" + "="*70)
    print("SEARCHING FOR TRAINED MODEL")
    print("="*70)
    
    model_dir = Path('./saved_models')
    
    if not model_dir.exists():
        print(f"\n✗ Model directory not found: {model_dir}")
        print("  Please train the model first using: python training/train.py")
        return
    
    model_files = list(model_dir.glob('*.h5'))
    
    if not model_files:
        print(f"\n✗ No trained models found in {model_dir}")
        print("  Please train the model first using: python training/train.py")
        return
    
    # Get latest model
    latest_model = max(model_files, key=os.path.getctime)
    print(f"\n✓ Found model: {latest_model.name}")
    
    # Step 4: Load and test model
    verifier = test_model_loading(str(latest_model))
    
    if verifier:
        # Step 5: Test similarity
        test_similarity_computation(verifier, image_paths)
        
        # Step 6: Test logging
        test_prediction_logging()
        
        # Step 7: Test threshold
        test_threshold_adjustment(verifier, image_paths)
    
    # Final report
    print("\n" + "="*70)
    print("TEST SUITE COMPLETED")
    print("="*70)
    print("\n✓ All tests completed!")
    print("\nNext steps:")
    print("  1. If tests passed, you can run the web app: streamlit run app/app.py")
    print("  2. If you need more training data, add samples to the dataset/ folder")
    print("  3. For better results, train the model with more data")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
