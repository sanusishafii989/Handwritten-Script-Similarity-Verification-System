"""
Dataset Loader Module
Handles loading handwritten samples from folder structure
"""

import os
import numpy as np
from pathlib import Path
from tqdm import tqdm
from .image_preprocessing import ImagePreprocessor


class DatasetLoader:
    """
    Loads handwritten samples from a folder structure
    Expected structure:
    dataset/
        person1/
            sample1.jpg
            sample2.jpg
        person2/
            sample1.jpg
            sample2.jpg
    """
    
    def __init__(self, dataset_path, target_size=128, preprocess=True):
        """
        Initialize the dataset loader
        
        Args:
            dataset_path (str): Path to dataset root folder
            target_size (int): Target image size for preprocessing
            preprocess (bool): Whether to preprocess images on load
        """
        self.dataset_path = dataset_path
        self.target_size = target_size
        self.preprocess = preprocess
        self.preprocessor = ImagePreprocessor(target_size=target_size)
        
        self.persons = {}
        self.person_to_id = {}
        self.id_to_person = {}
        self.all_images = []
        
        self._load_dataset_structure()
    
    def _load_dataset_structure(self):
        """
        Load dataset folder structure and create person mappings
        """
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset path not found: {self.dataset_path}")
        
        person_id = 0
        
        # Iterate through person folders
        for person_folder in sorted(os.listdir(self.dataset_path)):
            person_path = os.path.join(self.dataset_path, person_folder)
            
            # Skip if not a directory
            if not os.path.isdir(person_path):
                continue
            
            # Create person entry
            self.person_to_id[person_folder] = person_id
            self.id_to_person[person_id] = person_folder
            self.persons[person_id] = {
                'name': person_folder,
                'path': person_path,
                'samples': []
            }
            
            # Load all images for this person
            for image_file in sorted(os.listdir(person_path)):
                image_path = os.path.join(person_path, image_file)
                
                # Check if file is an image
                if self._is_image_file(image_file):
                    self.persons[person_id]['samples'].append(image_path)
                    self.all_images.append({
                        'path': image_path,
                        'person_id': person_id,
                        'person_name': person_folder
                    })
            
            person_id += 1
    
    @staticmethod
    def _is_image_file(filename):
        """
        Check if file is an image
        
        Args:
            filename (str): Filename to check
            
        Returns:
            bool: True if image file
        """
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}
        return Path(filename).suffix.lower() in valid_extensions
    
    def get_num_persons(self):
        """Get number of unique persons in dataset"""
        return len(self.persons)
    
    def get_num_images(self):
        """Get total number of images in dataset"""
        return len(self.all_images)
    
    def get_person_samples(self, person_id):
        """
        Get all samples for a person
        
        Args:
            person_id (int): Person ID
            
        Returns:
            list: Paths to all samples for this person
        """
        if person_id not in self.persons:
            raise ValueError(f"Person ID {person_id} not found")
        
        return self.persons[person_id]['samples']
    
    def get_person_name(self, person_id):
        """Get person name from ID"""
        return self.id_to_person.get(person_id, "Unknown")
    
    def load_image(self, image_path):
        """
        Load and preprocess a single image
        
        Args:
            image_path (str): Path to image
            
        Returns:
            numpy.ndarray: Loaded (and preprocessed if enabled) image
        """
        if self.preprocess:
            return self.preprocessor.preprocess(image_path)
        else:
            return self.preprocessor.load_image(image_path)
    
    def load_person_samples(self, person_id, as_batch=False):
        """
        Load all samples for a person
        
        Args:
            person_id (int): Person ID
            as_batch (bool): Whether to return as batch (stacked array)
            
        Returns:
            list or numpy.ndarray: Loaded images
        """
        samples = self.get_person_samples(person_id)
        images = []
        
        for sample_path in samples:
            try:
                img = self.load_image(sample_path)
                images.append(img)
            except Exception as e:
                print(f"Warning: Could not load image {sample_path}: {e}")
        
        if as_batch and images:
            return np.array(images)
        
        return images
    
    def get_dataset_stats(self):
        """
        Get dataset statistics
        
        Returns:
            dict: Statistics about the dataset
        """
        stats = {
            'total_persons': self.get_num_persons(),
            'total_images': self.get_num_images(),
            'persons': {}
        }
        
        for person_id, person_info in self.persons.items():
            stats['persons'][person_info['name']] = len(person_info['samples'])
        
        return stats
    
    def print_dataset_info(self):
        """Print dataset information to console"""
        stats = self.get_dataset_stats()
        
        print("\n" + "="*50)
        print("DATASET INFORMATION")
        print("="*50)
        print(f"Total Persons: {stats['total_persons']}")
        print(f"Total Images: {stats['total_images']}")
        print(f"Target Size: {self.target_size}x{self.target_size}")
        print(f"Preprocessing: {'Enabled' if self.preprocess else 'Disabled'}")
        print("\nPerson Breakdown:")
        print("-"*50)
        
        for person_name, count in stats['persons'].items():
            print(f"  {person_name}: {count} samples")
        
        print("="*50 + "\n")


class BatchGenerator:
    """
    Generates batches of images from dataset
    """
    
    def __init__(self, dataset_loader, batch_size=32):
        """
        Initialize batch generator
        
        Args:
            dataset_loader (DatasetLoader): Loaded dataset
            batch_size (int): Batch size
        """
        self.dataset_loader = dataset_loader
        self.batch_size = batch_size
        self.all_images = dataset_loader.all_images
    
    def generate_batches(self):
        """
        Generate batches of images
        
        Yields:
            tuple: (image_batch, person_id_batch)
        """
        num_batches = len(self.all_images) // self.batch_size
        
        for i in range(num_batches):
            batch_start = i * self.batch_size
            batch_end = batch_start + self.batch_size
            
            batch_images = []
            batch_labels = []
            
            for image_info in self.all_images[batch_start:batch_end]:
                img = self.dataset_loader.load_image(image_info['path'])
                batch_images.append(img)
                batch_labels.append(image_info['person_id'])
            
            yield np.array(batch_images), np.array(batch_labels)


def load_dataset(dataset_path, target_size=128, preprocess=True):
    """
    Convenience function to load dataset
    
    Args:
        dataset_path (str): Path to dataset
        target_size (int): Target image size
        preprocess (bool): Whether to preprocess
        
    Returns:
        DatasetLoader: Loaded dataset
    """
    return DatasetLoader(dataset_path, target_size=target_size, preprocess=preprocess)
