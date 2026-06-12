"""
Main Training Script
Orchestrates the complete training pipeline for Siamese network
"""

import os
import sys
import numpy as np
from pathlib import Path

# Add project parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from model.siamese_model import SiameseNetwork
from utils.dataset_loader import DatasetLoader
from utils.pair_generator import PairGenerator
from training.trainer import SiameseTrainer


def main():
    """
    Main training function
    """
    
    # ========== CONFIGURATION ==========
    print("\n" + "="*70)
    print("HANDWRITTEN VERIFICATION SYSTEM - TRAINING")
    print("="*70)
    
    # Dataset configuration
    project_root = Path(__file__).resolve().parent.parent
    DATASET_PATH = project_root / 'dataset'
    TARGET_SIZE = 128
    
    # Model configuration
    INPUT_SHAPE = (TARGET_SIZE, TARGET_SIZE, 1)
    EMBEDDING_DIM = 128
    
    # Training configuration
    NUM_PAIRS = 2000  # Number of training pairs to generate
    EPOCHS = 10
    BATCH_SIZE = 32
    LEARNING_RATE = 0.0001
    TRAIN_SPLIT = 0.8
    VAL_SPLIT = 0.1
    
    # Directory configuration
    OUTPUT_DIR = project_root / 'logs'
    MODEL_DIR = project_root / 'saved_models'
    
    print("\nCONFIGURATION:")
    print(f"  Dataset Path: {DATASET_PATH}")
    print(f"  Image Size: {TARGET_SIZE}x{TARGET_SIZE}")
    print(f"  Embedding Dimension: {EMBEDDING_DIM}")
    print(f"  Number of Pairs: {NUM_PAIRS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Learning Rate: {LEARNING_RATE}")
    print(f"  Epochs: {EPOCHS}")
    print("="*70)
    
    # ========== STEP 1: LOAD DATASET ==========
    print("\nSTEP 1: Loading dataset...")
    
    try:
        dataset_loader = DatasetLoader(
            DATASET_PATH,
            target_size=TARGET_SIZE,
            preprocess=True
        )
        dataset_loader.print_dataset_info()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}")
        print(f"Please create a dataset folder at: {os.path.abspath(DATASET_PATH)}")
        print("\nDataset structure should be:")
        print("dataset/")
        print("  person1/")
        print("    sample1.jpg")
        print("    sample2.jpg")
        print("  person2/")
        print("    sample1.jpg")
        print("    sample2.jpg")
        return
    
    # Verify minimum samples
    if dataset_loader.get_num_persons() < 2:
        print("ERROR: Need at least 2 persons in dataset for training")
        return
    
    # ========== STEP 2: BUILD MODEL ==========
    print("\nSTEP 2: Building Siamese network...")
    
    siamese = SiameseNetwork(
        input_shape=INPUT_SHAPE,
        embedding_dim=EMBEDDING_DIM
    )
    
    model = siamese.build_siamese_model()
    siamese.summary()
    
    # ========== STEP 3: INITIALIZE TRAINER ==========
    print("\nSTEP 3: Initializing trainer...")
    
    trainer = SiameseTrainer(
        model,
        dataset_loader,
        output_dir=OUTPUT_DIR,
        model_dir=MODEL_DIR
    )
    
    # ========== STEP 4: PREPARE DATA ==========
    print("\nSTEP 4: Preparing training data...")
    
    pair_generator = PairGenerator(dataset_loader)
    
    (train_data, val_data, test_data), batch_size = trainer.prepare_training_data(
        pair_generator,
        num_pairs=NUM_PAIRS,
        batch_size=BATCH_SIZE,
        train_split=TRAIN_SPLIT,
        validation_split=VAL_SPLIT
    )
    
    # ========== STEP 5: TRAIN MODEL ==========
    print("\nSTEP 5: Training model...")
    
    history = trainer.train(
        train_data,
        val_data,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE
    )
    
    # ========== STEP 6: EVALUATE MODEL ==========
    print("\nSTEP 6: Evaluating model...")
    
    test_metrics = trainer.evaluate(test_data, batch_size=BATCH_SIZE)
    
    # ========== STEP 7: SAVE MODEL & METRICS ==========
    print("\nSTEP 7: Saving model and metrics...")
    
    model_path = trainer.save_model('siamese_handwriting_model')
    
    # Plot training history
    trainer.plot_training_history()
    
    # Save training configuration
    training_config = {
        'dataset_path': DATASET_PATH,
        'image_size': TARGET_SIZE,
        'embedding_dim': EMBEDDING_DIM,
        'num_pairs': NUM_PAIRS,
        'batch_size': BATCH_SIZE,
        'learning_rate': LEARNING_RATE,
        'epochs': EPOCHS,
        'test_metrics': test_metrics,
        'dataset_stats': dataset_loader.get_dataset_stats()
    }
    
    trainer.save_training_config(training_config)
    
    # ========== TRAINING COMPLETE ==========
    print("\n" + "="*70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*70)
    print(f"\nModel saved to: {model_path}")
    print(f"Logs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print(f"Metrics saved to: {os.path.abspath(MODEL_DIR)}")
    print("\nNext step: Use app.py to run the Streamlit application")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
