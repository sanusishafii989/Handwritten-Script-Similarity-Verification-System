"""
Inference Module
Handles prediction and similarity comparison
"""

import os
import numpy as np
from pathlib import Path
from datetime import datetime
import json


class HandwritingVerifier:
    """
    Performs handwriting verification using trained Siamese network
    """
    
    def __init__(self, model_path, preprocessor, similarity_threshold=0.5):
        """
        Initialize verifier
        
        Args:
            model_path (str): Path to saved Siamese model
            preprocessor: ImagePreprocessor instance
            similarity_threshold (float): Threshold for same writer classification
        """
        self.model_path = model_path
        self.preprocessor = preprocessor
        self.similarity_threshold = similarity_threshold
        self.model = None
        
        self._load_model()
    
    def _load_model(self):
        """Load the trained model"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at: {self.model_path}")
        
        try:
            import tensorflow as tf
        except ImportError as e:
            raise ImportError(
                "TensorFlow is not available in the current environment. "
                "Install compatible versions before loading the model."
            ) from e
        
        try:
            self.model = tf.keras.models.load_model(self.model_path, safe_mode=False)
            print(f"Model loaded successfully from: {self.model_path}")
        except TypeError:
            # Fallback for TensorFlow versions without safe_mode support
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded successfully from: {self.model_path} (fallback without safe_mode)")
        except Exception as e:
            raise ValueError(f"Error loading model: {e}")
    
    def preprocess_images(self, image1_path, image2_path):
        """
        Preprocess two images
        
        Args:
            image1_path (str): Path to first image
            image2_path (str): Path to second image
            
        Returns:
            tuple: (preprocessed_image1, preprocessed_image2)
        """
        img1 = self.preprocessor.preprocess(image1_path)
        img2 = self.preprocessor.preprocess(image2_path)
        
        return img1, img2
    
    def preprocess_arrays(self, image1_array, image2_array):
        """
        Preprocess image arrays
        
        Args:
            image1_array (numpy.ndarray): First image array
            image2_array (numpy.ndarray): Second image array
            
        Returns:
            tuple: (preprocessed_image1, preprocessed_image2)
        """
        img1 = self.preprocessor.preprocess_array(image1_array)
        img2 = self.preprocessor.preprocess_array(image2_array)
        
        return img1, img2
    
    def compute_similarity(self, image1, image2):
        """
        Compute similarity between two images
        
        Args:
            image1 (numpy.ndarray): First image (shape: (height, width, 1))
            image2 (numpy.ndarray): Second image (shape: (height, width, 1))
            
        Returns:
            float: Similarity score (0-1)
        """
        # Add batch dimension
        img1_batch = np.expand_dims(image1, axis=0)
        img2_batch = np.expand_dims(image2, axis=0)
        
        # Get prediction
        similarity = self.model.predict(
            [img1_batch, img2_batch],
            verbose=0
        )[0][0]
        
        return float(similarity)
    
    def verify(self, image1_path, image2_path):
        """
        Verify if two handwriting samples are from same writer
        
        Args:
            image1_path (str): Path to first image
            image2_path (str): Path to second image
            
        Returns:
            dict: Verification result with similarity score and prediction
        """
        # Preprocess images
        img1, img2 = self.preprocess_images(image1_path, image2_path)
        
        # Compute similarity
        similarity = self.compute_similarity(img1, img2)
        
        # Make decision
        is_same_writer = similarity >= self.similarity_threshold
        
        result = {
            'similarity_score': round(float(similarity), 4),
            'similarity_percentage': round(float(similarity) * 100, 2),
            'is_same_writer': bool(is_same_writer),
            'threshold': self.similarity_threshold,
            'prediction': 'SAME WRITER' if is_same_writer else 'DIFFERENT WRITER',
            'confidence': round(abs(similarity - self.similarity_threshold) * 100, 2)
        }
        
        return result
    
    def verify_arrays(self, image1_array, image2_array):
        """
        Verify using image arrays
        
        Args:
            image1_array (numpy.ndarray): First image array
            image2_array (numpy.ndarray): Second image array
            
        Returns:
            dict: Verification result
        """
        # Preprocess arrays
        img1, img2 = self.preprocess_arrays(image1_array, image2_array)
        
        # Compute similarity
        similarity = self.compute_similarity(img1, img2)
        
        # Make decision
        is_same_writer = similarity >= self.similarity_threshold
        
        result = {
            'similarity_score': round(float(similarity), 4),
            'similarity_percentage': round(float(similarity) * 100, 2),
            'is_same_writer': bool(is_same_writer),
            'threshold': self.similarity_threshold,
            'prediction': 'SAME WRITER' if is_same_writer else 'DIFFERENT WRITER',
            'confidence': round(abs(similarity - self.similarity_threshold) * 100, 2)
        }
        
        return result
    
    def set_similarity_threshold(self, threshold):
        """
        Set similarity threshold for classification
        
        Args:
            threshold (float): Threshold value (0-1)
        """
        if not (0 <= threshold <= 1):
            raise ValueError("Threshold must be between 0 and 1")
        
        self.similarity_threshold = threshold


class PredictionLogger:
    """
    Logs prediction results for auditing and analysis
    """
    
    def __init__(self, log_dir='./logs'):
        """
        Initialize logger
        
        Args:
            log_dir (str): Directory to save logs
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(log_dir, 'predictions.jsonl')
    
    def log_prediction(self, image1_path, image2_path, result, user_info=None):
        """
        Log a prediction
        
        Args:
            image1_path (str): Path to first image
            image2_path (str): Path to second image
            result (dict): Prediction result
            user_info (dict): Optional user information
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'image1': str(image1_path),
            'image2': str(image2_path),
            'similarity_score': result['similarity_score'],
            'prediction': result['prediction'],
            'confidence': result['confidence']
        }
        
        if user_info:
            log_entry.update(user_info)
        
        # Append to log file
        try:
            with open(self.log_file, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
        except Exception as e:
            print(f"Warning: Could not log prediction: {e}")
    
    def get_prediction_history(self):
        """
        Get prediction history
        
        Returns:
            list: List of prediction entries
        """
        history = []
        
        try:
            with open(self.log_file, 'r') as f:
                for line in f:
                    if line.strip():
                        history.append(json.loads(line))
        except FileNotFoundError:
            pass
        
        return history
    
    def get_accuracy_stats(self):
        """
        Get accuracy statistics from logs
        
        Returns:
            dict: Statistics
        """
        history = self.get_prediction_history()
        
        if not history:
            return {'total_predictions': 0}
        
        # Count predictions
        same_writer_count = sum(1 for h in history if h['prediction'] == 'SAME WRITER')
        diff_writer_count = len(history) - same_writer_count
        
        # Average confidence
        avg_confidence = np.mean([h['confidence'] for h in history])
        
        stats = {
            'total_predictions': len(history),
            'same_writer_predictions': same_writer_count,
            'different_writer_predictions': diff_writer_count,
            'average_confidence': round(float(avg_confidence), 2)
        }
        
        return stats


def load_verifier(model_path, preprocessor, threshold=0.5):
    """
    Convenience function to create verifier
    
    Args:
        model_path (str): Path to model
        preprocessor: ImagePreprocessor instance
        threshold (float): Similarity threshold
        
    Returns:
        HandwritingVerifier: Initialized verifier
    """
    return HandwritingVerifier(model_path, preprocessor, similarity_threshold=threshold)
