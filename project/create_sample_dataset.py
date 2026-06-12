"""
Sample Dataset Creator
Generates synthetic handwriting-like images for testing and demonstration
"""

import os
import numpy as np
import cv2
from pathlib import Path


def create_sample_handwriting(person_name, num_samples=5, output_dir='dataset'):
    """
    Create synthetic handwriting-like images for a person
    
    Args:
        person_name (str): Name/ID of the person
        num_samples (int): Number of samples to create
        output_dir (str): Output directory
    """
    # Create person folder
    person_dir = os.path.join(output_dir, person_name)
    os.makedirs(person_dir, exist_ok=True)
    
    print(f"\nCreating {num_samples} samples for {person_name}...")
    
    for sample_num in range(1, num_samples + 1):
        # Create blank image
        img = np.ones((256, 256), dtype=np.uint8) * 255
        
        # Add random lines to simulate handwriting
        num_strokes = np.random.randint(5, 10)
        
        for _ in range(num_strokes):
            # Random starting point
            x1 = np.random.randint(20, 200)
            y1 = np.random.randint(30, 200)
            
            # Random ending point
            x2 = x1 + np.random.randint(-100, 100)
            y2 = y1 + np.random.randint(-100, 100)
            
            # Ensure within bounds
            x2 = np.clip(x2, 20, 220)
            y2 = np.clip(y2, 30, 220)
            
            # Draw line with varying thickness
            thickness = np.random.randint(1, 3)
            cv2.line(img, (x1, y1), (x2, y2), 0, thickness)
        
        # Add slight variations with text
        text = f"{person_name} {sample_num}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, text, (30, 50), font, 0.6, 50, 1)
        
        # Add some noise
        noise = np.random.normal(0, 5, img.shape)
        img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
        
        # Save image
        filename = f"sample_{sample_num}.jpg"
        filepath = os.path.join(person_dir, filename)
        cv2.imwrite(filepath, img)
        
        print(f"  ✓ Created: {filepath}")
    
    print(f"  ✅ {num_samples} samples created for {person_name}")


def main():
    """Create sample dataset"""
    
    print("=" * 70)
    print("SAMPLE DATASET CREATOR")
    print("=" * 70)
    print("\nThis script creates synthetic handwriting-like images")
    print("for testing and demonstration purposes.\n")
    
    # Create dataset folder
    os.makedirs('dataset', exist_ok=True)
    
    # Create samples for multiple persons
    persons = {
        'person_1': 5,  # 5 samples
        'person_2': 5,  # 5 samples
        'person_3': 4,  # 4 samples
        'person_4': 4,  # 4 samples
        'person_5': 3   # 3 samples
    }
    
    total_images = 0
    
    for person_name, num_samples in persons.items():
        create_sample_handwriting(person_name, num_samples=num_samples)
        total_images += num_samples
    
    print("\n" + "=" * 70)
    print("DATASET CREATION COMPLETE")
    print("=" * 70)
    print(f"\n✅ Created sample dataset with:")
    print(f"   - {len(persons)} persons")
    print(f"   - {total_images} total images")
    print(f"   - Location: dataset/")
    print("\nDataset structure:")
    for person_name, num_samples in persons.items():
        print(f"  {person_name}/")
        for i in range(1, num_samples + 1):
            print(f"    ├─ sample_{i}.jpg")
    
    print("\n⚠️  Note: This is a synthetic dataset for testing only!")
    print("     For better results, use real handwriting samples.\n")
    print("Next steps:")
    print("  1. (Optional) Replace sample images with real handwriting")
    print("  2. Run: python training/train.py")
    print("  3. Run: python test_model.py")
    print("  4. Run: streamlit run app/app.py")
    print("=" * 70 + "\n")


if __name__ == '__main__':
    main()
