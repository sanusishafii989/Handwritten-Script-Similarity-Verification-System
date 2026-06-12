"""
Pair Generator Module
Generates training pairs (positive and negative) for Siamese network
"""

import numpy as np
import random
from tqdm import tqdm


class PairGenerator:
    """
    Generates training pairs for Siamese network training.
    - Positive pairs: Two samples from the same person
    - Negative pairs: Samples from different persons
    """
    
    def __init__(self, dataset_loader, random_state=42):
        """
        Initialize pair generator
        
        Args:
            dataset_loader (DatasetLoader): Loaded dataset
            random_state (int): Random seed for reproducibility
        """
        self.dataset_loader = dataset_loader
        self.random_state = random_state
        random.seed(random_state)
        np.random.seed(random_state)
    
    def generate_pairs(self, num_pairs=1000, positive_ratio=0.5):
        """
        Generate training pairs
        
        Args:
            num_pairs (int): Total number of pairs to generate
            positive_ratio (float): Ratio of positive pairs (0-1)
            
        Returns:
            tuple: (image1_paths, image2_paths, labels)
                   labels: 1 for positive (same person), 0 for negative (different person)
        """
        image1_paths = []
        image2_paths = []
        labels = []
        
        num_positive = int(num_pairs * positive_ratio)
        num_negative = num_pairs - num_positive
        
        # Generate positive pairs
        print(f"Generating {num_positive} positive pairs...")
        for _ in tqdm(range(num_positive)):
            # Random person
            person_id = random.choice(list(self.dataset_loader.persons.keys()))
            samples = self.dataset_loader.get_person_samples(person_id)
            
            # Need at least 2 samples per person for positive pairs
            if len(samples) < 2:
                continue
            
            # Select two different samples from same person
            img1, img2 = random.sample(samples, 2)
            
            image1_paths.append(img1)
            image2_paths.append(img2)
            labels.append(1)  # Positive pair
        
        # Generate negative pairs
        print(f"Generating {num_negative} negative pairs...")
        person_ids = list(self.dataset_loader.persons.keys())
        
        for _ in tqdm(range(num_negative)):
            # Select two different persons
            if len(person_ids) < 2:
                print("Warning: Not enough persons for negative pairs")
                break
            
            person1_id, person2_id = random.sample(person_ids, 2)
            
            # Get random samples from each person
            samples1 = self.dataset_loader.get_person_samples(person1_id)
            samples2 = self.dataset_loader.get_person_samples(person2_id)
            
            if samples1 and samples2:
                img1 = random.choice(samples1)
                img2 = random.choice(samples2)
                
                image1_paths.append(img1)
                image2_paths.append(img2)
                labels.append(0)  # Negative pair
        
        return image1_paths, image2_paths, np.array(labels)
    
    def generate_triplets(self, num_triplets=1000):
        """
        Generate triplets for triplet loss (anchor, positive, negative)
        
        Args:
            num_triplets (int): Number of triplets to generate
            
        Returns:
            tuple: (anchor_paths, positive_paths, negative_paths)
        """
        anchor_paths = []
        positive_paths = []
        negative_paths = []
        
        print(f"Generating {num_triplets} triplets...")
        person_ids = list(self.dataset_loader.persons.keys())
        
        if len(person_ids) < 2:
            raise ValueError("Need at least 2 persons for triplet generation")
        
        for _ in tqdm(range(num_triplets)):
            # Choose anchor person
            anchor_person_id = random.choice(person_ids)
            anchor_samples = self.dataset_loader.get_person_samples(anchor_person_id)
            
            if len(anchor_samples) < 2:
                continue
            
            # Anchor and positive from same person
            anchor_img, positive_img = random.sample(anchor_samples, 2)
            
            # Negative from different person
            negative_person_id = random.choice([p for p in person_ids if p != anchor_person_id])
            negative_samples = self.dataset_loader.get_person_samples(negative_person_id)
            
            if negative_samples:
                negative_img = random.choice(negative_samples)
                
                anchor_paths.append(anchor_img)
                positive_paths.append(positive_img)
                negative_paths.append(negative_img)
        
        return anchor_paths, positive_paths, negative_paths
    
    def load_pair_batch(self, image1_paths, image2_paths, labels, batch_size=32, shuffle=True):
        """
        Load batches of image pairs
        
        Args:
            image1_paths (list): Paths to first images
            image2_paths (list): Paths to second images
            labels (numpy.ndarray): Labels (1 for same, 0 for different)
            batch_size (int): Batch size
            shuffle (bool): Whether to shuffle data
            
        Yields:
            tuple: (batch_img1, batch_img2, batch_labels)
        """
        # Create indices
        indices = np.arange(len(image1_paths))
        
        if shuffle:
            np.random.shuffle(indices)
        
        # Create batches
        for batch_start in range(0, len(indices), batch_size):
            batch_end = min(batch_start + batch_size, len(indices))
            batch_indices = indices[batch_start:batch_end]
            
            batch_img1 = []
            batch_img2 = []
            batch_labels_list = []
            
            for idx in batch_indices:
                try:
                    img1 = self.dataset_loader.load_image(image1_paths[idx])
                    img2 = self.dataset_loader.load_image(image2_paths[idx])
                    
                    batch_img1.append(img1)
                    batch_img2.append(img2)
                    batch_labels_list.append(labels[idx])
                except Exception as e:
                    print(f"Warning: Could not load pair {idx}: {e}")
            
            if batch_img1 and batch_img2:
                yield (np.array(batch_img1), 
                       np.array(batch_img2), 
                       np.array(batch_labels_list))
    
    def get_pair_stats(self, labels):
        """
        Get statistics about generated pairs
        
        Args:
            labels (numpy.ndarray): Pair labels
            
        Returns:
            dict: Statistics
        """
        num_positive = np.sum(labels)
        num_negative = len(labels) - num_positive
        
        stats = {
            'total_pairs': len(labels),
            'positive_pairs': num_positive,
            'negative_pairs': num_negative,
            'positive_ratio': num_positive / len(labels) if len(labels) > 0 else 0
        }
        
        return stats
    
    def print_pair_stats(self, labels):
        """Print pair statistics"""
        stats = self.get_pair_stats(labels)
        
        print("\n" + "="*50)
        print("PAIR GENERATION STATISTICS")
        print("="*50)
        print(f"Total Pairs: {stats['total_pairs']}")
        print(f"Positive Pairs (Same Writer): {stats['positive_pairs']}")
        print(f"Negative Pairs (Different Writer): {stats['negative_pairs']}")
        print(f"Positive Ratio: {stats['positive_ratio']:.2%}")
        print("="*50 + "\n")


def generate_training_pairs(dataset_loader, num_pairs=1000, positive_ratio=0.5):
    """
    Convenience function to generate training pairs
    
    Args:
        dataset_loader: Loaded dataset
        num_pairs (int): Number of pairs
        positive_ratio (float): Ratio of positive pairs
        
    Returns:
        tuple: (image1_paths, image2_paths, labels)
    """
    generator = PairGenerator(dataset_loader)
    return generator.generate_pairs(num_pairs, positive_ratio)
