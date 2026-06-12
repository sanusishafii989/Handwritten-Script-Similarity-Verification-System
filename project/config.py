"""
Configuration File
Central place to configure the Handwritten Verification System
"""

# ========== DATASET CONFIGURATION ==========
DATASET_CONFIG = {
    'path': './dataset',                 # Path to dataset folder
    'target_size': 128,                  # Image size (128x128)
    'preprocess': True,                  # Preprocess images on load
    'valid_extensions': ['.jpg', '.jpeg', '.png', '.bmp', '.tiff'],
}

# ========== IMAGE PREPROCESSING CONFIGURATION ==========
PREPROCESSING_CONFIG = {
    'target_size': 128,                  # Target image size
    'grayscale': True,                   # Convert to grayscale
    'denoise_method': 'bilateral',       # 'bilateral', 'morphology', 'gaussian'
    'apply_threshold': False,            # Apply thresholding
    'threshold_method': 'otsu',          # 'otsu', 'adaptive'
    'normalize': True,                   # Normalize to 0-1
    'standardize': True,                 # Standardize (zero mean, unit variance)
}

# ========== MODEL CONFIGURATION ==========
MODEL_CONFIG = {
    'input_shape': (128, 128, 1),        # Input shape (height, width, channels)
    'embedding_dim': 128,                # Embedding dimension
    'similarity_threshold': 0.5,         # Default threshold for classification
    'similarity_metric': 'cosine',       # 'cosine' or 'euclidean'
}

# ========== TRAINING CONFIGURATION ==========
TRAINING_CONFIG = {
    'num_pairs': 2000,                   # Number of training pairs
    'positive_ratio': 0.5,               # Ratio of positive pairs
    'batch_size': 32,                    # Batch size
    'epochs': 50,                        # Number of epochs
    'learning_rate': 0.0001,             # Learning rate
    'optimizer': 'adam',                 # Optimizer
    'loss_function': 'binary_crossentropy',  # Loss function
    'train_split': 0.8,                  # Training data split
    'val_split': 0.1,                    # Validation data split
    'early_stopping_patience': 10,       # Early stopping patience
    'reduce_lr_factor': 0.5,             # Learning rate reduction factor
    'reduce_lr_patience': 5,             # Learning rate reduction patience
}

# ========== INFERENCE CONFIGURATION ==========
INFERENCE_CONFIG = {
    'similarity_threshold': 0.5,         # Threshold for same writer classification
    'confidence_threshold': 0.0,         # Minimum confidence for prediction
    'batch_inference': False,            # Enable batch inference
}

# ========== APPLICATION CONFIGURATION ==========
APP_CONFIG = {
    'title': 'Handwritten Verification System',
    'description': 'Compare two handwritten samples to determine if written by same person',
    'theme': 'light',                    # 'light' or 'dark'
    'allow_download': True,              # Allow downloading results
    'enable_logging': True,              # Enable prediction logging
    'log_directory': './logs',           # Directory for logs
}

# ========== DIRECTORY CONFIGURATION ==========
DIRECTORIES = {
    'dataset': './dataset',
    'models': './saved_models',
    'logs': './logs',
    'temp': './temp_uploads',
    'app': './app',
    'utils': './utils',
    'training': './training',
}

# ========== ADVANCED CONFIGURATION ==========
ADVANCED_CONFIG = {
    'use_gpu': True,                     # Use GPU if available
    'mixed_precision': False,            # Use mixed precision training
    'data_augmentation': False,          # Enable data augmentation
    'class_weights': False,              # Use class weights
    'verbose': 1,                        # Verbosity level (0, 1, 2)
}

# ========== HELPER FUNCTIONS ==========

def get_config():
    """Get complete configuration"""
    return {
        'dataset': DATASET_CONFIG,
        'preprocessing': PREPROCESSING_CONFIG,
        'model': MODEL_CONFIG,
        'training': TRAINING_CONFIG,
        'inference': INFERENCE_CONFIG,
        'app': APP_CONFIG,
        'directories': DIRECTORIES,
        'advanced': ADVANCED_CONFIG,
    }


def print_config():
    """Print current configuration"""
    import json
    config = get_config()
    print(json.dumps(config, indent=2))


def validate_config():
    """Validate configuration values"""
    errors = []
    
    # Validate ranges
    if not (0 <= PREPROCESSING_CONFIG['target_size'] <= 512):
        errors.append("target_size must be between 0 and 512")
    
    if not (0 <= TRAINING_CONFIG['positive_ratio'] <= 1):
        errors.append("positive_ratio must be between 0 and 1")
    
    if TRAINING_CONFIG['batch_size'] < 1:
        errors.append("batch_size must be >= 1")
    
    if TRAINING_CONFIG['epochs'] < 1:
        errors.append("epochs must be >= 1")
    
    if TRAINING_CONFIG['learning_rate'] <= 0:
        errors.append("learning_rate must be > 0")
    
    if not (0 <= MODEL_CONFIG['similarity_threshold'] <= 1):
        errors.append("similarity_threshold must be between 0 and 1")
    
    if not (0 <= TRAINING_CONFIG['train_split'] <= 1):
        errors.append("train_split must be between 0 and 1")
    
    if not (0 <= TRAINING_CONFIG['val_split'] <= 1):
        errors.append("val_split must be between 0 and 1")
    
    if TRAINING_CONFIG['train_split'] + TRAINING_CONFIG['val_split'] > 1:
        errors.append("train_split + val_split must be <= 1")
    
    return errors


if __name__ == '__main__':
    print("Configuration Validator\n")
    
    errors = validate_config()
    
    if errors:
        print("❌ Configuration errors found:")
        for error in errors:
            print(f"   - {error}")
    else:
        print("✅ Configuration is valid!")
        print("\nCurrent Configuration:")
        print_config()
