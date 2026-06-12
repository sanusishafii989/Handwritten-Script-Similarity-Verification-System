"""
Image Preprocessing Module
Handles all image operations for handwriting samples
"""

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import os


class ImagePreprocessor:
    """
    Preprocesses handwritten script images for the Siamese network.
    Handles grayscale conversion, resizing, noise removal, and normalization.
    """
    
    def __init__(self, target_size=128):
        """
        Initialize the preprocessor
        
        Args:
            target_size (int): Target image dimensions (square). Default: 128
        """
        self.target_size = target_size
    
    def load_image(self, image_path):
        """
        Load an image from file path
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            numpy.ndarray: Loaded image as numpy array
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Load image using OpenCV
        image = cv2.imread(image_path)
        
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        return image
    
    def convert_to_grayscale(self, image):
        """
        Convert image to grayscale
        
        Args:
            image (numpy.ndarray): Input image (BGR or RGB)
            
        Returns:
            numpy.ndarray: Grayscale image
        """
        if len(image.shape) == 3:
            # Convert BGR to grayscale (OpenCV uses BGR by default)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            # Already grayscale
            gray = image
        
        return gray
    
    def resize_image(self, image, size=None):
        """
        Resize image to target size
        
        Args:
            image (numpy.ndarray): Input image
            size (int): Target size. If None, uses self.target_size
            
        Returns:
            numpy.ndarray: Resized image
        """
        if size is None:
            size = self.target_size
        
        # Use interpolation for better quality
        resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LANCZOS4)
        
        return resized
    
    def remove_noise(self, image, method='bilateral'):
        """
        Remove noise from image
        
        Args:
            image (numpy.ndarray): Input grayscale image
            method (str): Denoising method - 'bilateral', 'morphology', or 'gaussian'
            
        Returns:
            numpy.ndarray: Denoised image
        """
        if method == 'bilateral':
            # Bilateral filter - preserves edges while smoothing
            denoised = cv2.bilateralFilter(image, 9, 75, 75)
        
        elif method == 'morphology':
            # Morphological opening to remove small noise
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            denoised = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
        
        elif method == 'gaussian':
            # Gaussian blur
            denoised = cv2.GaussianBlur(image, (5, 5), 0)
        
        else:
            raise ValueError(f"Unknown denoising method: {method}")
        
        return denoised
    
    def apply_thresholding(self, image, method='otsu'):
        """
        Apply thresholding to binarize image
        
        Args:
            image (numpy.ndarray): Input grayscale image
            method (str): Thresholding method - 'otsu' or 'adaptive'
            
        Returns:
            numpy.ndarray: Thresholded image
        """
        if method == 'otsu':
            # Otsu's automatic thresholding
            _, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        elif method == 'adaptive':
            # Adaptive thresholding for varying lighting
            thresh = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2
            )
        
        else:
            raise ValueError(f"Unknown thresholding method: {method}")
        
        return thresh
    
    def normalize_image(self, image):
        """
        Normalize image to 0-1 range
        
        Args:
            image (numpy.ndarray): Input image (uint8)
            
        Returns:
            numpy.ndarray: Normalized image (float32, 0-1 range)
        """
        # Convert to float and normalize
        normalized = image.astype(np.float32) / 255.0
        
        return normalized
    
    def standardize_image(self, image):
        """
        Standardize image (zero mean, unit variance)
        
        Args:
            image (numpy.ndarray): Input normalized image
            
        Returns:
            numpy.ndarray: Standardized image
        """
        mean = np.mean(image)
        std = np.std(image)
        
        if std == 0:
            return image
        
        standardized = (image - mean) / std
        
        return standardized
    
    def preprocess(self, image_path, apply_threshold=False, standardize=True):
        """
        Complete preprocessing pipeline for a single image
        
        Args:
            image_path (str): Path to image file
            apply_threshold (bool): Whether to apply thresholding
            standardize (bool): Whether to standardize the image
            
        Returns:
            numpy.ndarray: Preprocessed image (normalized, shape: (target_size, target_size))
        """
        # Load image
        image = self.load_image(image_path)
        
        # Convert to grayscale
        image = self.convert_to_grayscale(image)
        
        # Remove noise
        image = self.remove_noise(image, method='bilateral')
        
        # Apply thresholding if requested
        if apply_threshold:
            image = self.apply_thresholding(image, method='otsu')
        
        # Resize to target size
        image = self.resize_image(image, self.target_size)
        
        # Normalize
        image = self.normalize_image(image)
        
        # Standardize if requested
        if standardize:
            image = self.standardize_image(image)
        
        # Add channel dimension (grayscale images need 1 channel)
        image = np.expand_dims(image, axis=-1)
        
        return image
    
    def preprocess_array(self, image_array, apply_threshold=False, standardize=True):
        """
        Preprocess an image already loaded as numpy array
        
        Args:
            image_array (numpy.ndarray): Image as numpy array
            apply_threshold (bool): Whether to apply thresholding
            standardize (bool): Whether to standardize the image
            
        Returns:
            numpy.ndarray: Preprocessed image
        """
        image = image_array.copy()
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            image = self.convert_to_grayscale(image)
        
        # Remove noise
        image = self.remove_noise(image, method='bilateral')
        
        # Apply thresholding if requested
        if apply_threshold:
            image = self.apply_thresholding(image, method='otsu')
        
        # Resize
        image = self.resize_image(image, self.target_size)
        
        # Normalize
        image = self.normalize_image(image)
        
        # Standardize if requested
        if standardize:
            image = self.standardize_image(image)
        
        # Add channel dimension
        image = np.expand_dims(image, axis=-1)
        
        return image


def preprocess_image_for_model(image_path, target_size=128):
    """
    Convenience function for single image preprocessing
    
    Args:
        image_path (str): Path to image
        target_size (int): Target image size
        
    Returns:
        numpy.ndarray: Preprocessed image
    """
    preprocessor = ImagePreprocessor(target_size=target_size)
    return preprocessor.preprocess(image_path)


def preprocess_image_array(image_array, target_size=128):
    """
    Convenience function for preprocessing numpy array
    
    Args:
        image_array (numpy.ndarray): Image array
        target_size (int): Target image size
        
    Returns:
        numpy.ndarray: Preprocessed image
    """
    preprocessor = ImagePreprocessor(target_size=target_size)
    return preprocessor.preprocess_array(image_array)
