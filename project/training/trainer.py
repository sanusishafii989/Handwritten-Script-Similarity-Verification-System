"""
Training Pipeline Module
Handles complete training workflow for Siamese network
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, TensorBoard
)
import json
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm


class SiameseTrainer:
    """
    Handles training of Siamese network on handwritten samples
    """
    
    def __init__(self, model, dataset_loader, output_dir='./logs', model_dir='./saved_models'):
        """
        Initialize trainer
        
        Args:
            model: Siamese network model
            dataset_loader: DatasetLoader instance
            output_dir (str): Directory for logs and metrics
            model_dir (str): Directory to save models
        """
        self.model = model
        self.dataset_loader = dataset_loader
        self.output_dir = output_dir
        self.model_dir = model_dir
        self.history = None
        self.training_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create directories
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
    
    def prepare_training_data(self, pair_generator, num_pairs=2000, batch_size=32, 
                             train_split=0.8, validation_split=0.1):
        """
        Prepare training and validation data
        
        Args:
            pair_generator: PairGenerator instance
            num_pairs (int): Total number of pairs to generate
            batch_size (int): Batch size for training
            train_split (float): Fraction for training
            validation_split (float): Fraction for validation
            
        Returns:
            tuple: (train_data, val_data, test_data)
        """
        print("\n" + "="*60)
        print("PREPARING TRAINING DATA")
        print("="*60)
        
        # Generate pairs
        img1_paths, img2_paths, labels = pair_generator.generate_pairs(
            num_pairs=num_pairs, positive_ratio=0.5
        )
        
        pair_generator.print_pair_stats(labels)
        
        # Shuffle the generated pairs before splitting to ensure train/val/test have balanced labels
        indices = np.arange(len(labels))
        np.random.shuffle(indices)
        img1_paths = [img1_paths[i] for i in indices]
        img2_paths = [img2_paths[i] for i in indices]
        labels = labels[indices]
        
        # Split data
        num_train = int(len(labels) * train_split)
        num_val = int(len(labels) * validation_split)
        
        train_img1 = img1_paths[:num_train]
        train_img2 = img2_paths[:num_train]
        train_labels = labels[:num_train]
        
        val_img1 = img1_paths[num_train:num_train+num_val]
        val_img2 = img2_paths[num_train:num_train+num_val]
        val_labels = labels[num_train:num_train+num_val]
        
        test_img1 = img1_paths[num_train+num_val:]
        test_img2 = img2_paths[num_train+num_val:]
        test_labels = labels[num_train+num_val:]
        
        print(f"\nData Split:")
        print(f"  Training samples: {len(train_labels)}")
        print(f"  Validation samples: {len(val_labels)}")
        print(f"  Test samples: {len(test_labels)}")
        print("="*60 + "\n")
        
        return (
            (train_img1, train_img2, train_labels),
            (val_img1, val_img2, val_labels),
            (test_img1, test_img2, test_labels)
        ), batch_size
    
    def create_data_generator(self, img1_paths, img2_paths, labels, batch_size=32, shuffle=True):
        """
        Create a data generator for training
        
        Args:
            img1_paths (list): Paths to first images
            img2_paths (list): Paths to second images
            labels (numpy.ndarray): Labels
            batch_size (int): Batch size
            shuffle (bool): Whether to shuffle
            
        Yields:
            tuple: ([batch_img1, batch_img2], batch_labels)
        """
        indices = np.arange(len(labels))
        
        if shuffle:
            np.random.shuffle(indices)
        
        for batch_start in range(0, len(indices), batch_size):
            batch_end = min(batch_start + batch_size, len(indices))
            batch_indices = indices[batch_start:batch_end]
            
            batch_img1_list = []
            batch_img2_list = []
            batch_labels_list = []
            
            for idx in batch_indices:
                try:
                    img1 = self.dataset_loader.load_image(img1_paths[idx])
                    img2 = self.dataset_loader.load_image(img2_paths[idx])
                    
                    batch_img1_list.append(img1)
                    batch_img2_list.append(img2)
                    batch_labels_list.append(labels[idx])
                except Exception as e:
                    print(f"Warning: Could not load pair: {e}")
            
            if batch_img1_list:
                batch_img1 = np.array(batch_img1_list)
                batch_img2 = np.array(batch_img2_list)
                batch_labels = np.array(batch_labels_list).astype(np.float32)
                
                yield ([batch_img1, batch_img2], batch_labels)
    
    def compile_model(self, learning_rate=0.0001):
        """
        Compile the model with optimizer and loss
        
        Args:
            learning_rate (float): Learning rate for Adam optimizer
        """
        optimizer = Adam(learning_rate=learning_rate)
        
        self.model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 
                    keras.metrics.AUC(name='auc'),
                    keras.metrics.Precision(name='precision'),
                    keras.metrics.Recall(name='recall')]
        )
        
        print("Model compiled successfully!")
    
    def get_callbacks(self, patience=10):
        """
        Create callbacks for training
        
        Args:
            patience (int): Early stopping patience
            
        Returns:
            list: List of callbacks
        """
        model_checkpoint = ModelCheckpoint(
            os.path.join(self.model_dir, f"best_model_{self.training_timestamp}.h5"),
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        )
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        callbacks = [model_checkpoint, early_stopping, reduce_lr]
        return callbacks
    
    def train(self, train_data, val_data, epochs=50, batch_size=32, learning_rate=0.0001):
        """
        Train the Siamese network
        
        Args:
            train_data (tuple): (img1_paths, img2_paths, labels)
            val_data (tuple): (img1_paths, img2_paths, labels)
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            learning_rate (float): Learning rate
            
        Returns:
            dict: Training history
        """
        print("\n" + "="*60)
        print("STARTING TRAINING")
        print("="*60)
        
        # Compile model
        self.compile_model(learning_rate=learning_rate)
        
        # Get callbacks
        callbacks = self.get_callbacks()
        
        # Load all data into memory for faster training
        print("Loading training data into memory...")
        train_img1 = np.array([self.dataset_loader.load_image(p) for p in tqdm(train_data[0], desc="Loading img1")])
        train_img2 = np.array([self.dataset_loader.load_image(p) for p in tqdm(train_data[1], desc="Loading img2")])
        train_labels = np.array(train_data[2]).astype(np.float32).reshape(-1, 1)
        
        print("Loading validation data into memory...")
        val_img1 = np.array([self.dataset_loader.load_image(p) for p in tqdm(val_data[0], desc="Loading val_img1")])
        val_img2 = np.array([self.dataset_loader.load_image(p) for p in tqdm(val_data[1], desc="Loading val_img2")])
        val_labels = np.array(val_data[2]).astype(np.float32).reshape(-1, 1)
        
        # Train model
        self.history = self.model.fit(
            [train_img1, train_img2], train_labels,
            batch_size=batch_size,
            epochs=epochs,
            validation_data=([val_img1, val_img2], val_labels),
            callbacks=callbacks,
            verbose=1
        )
        
        print("="*60)
        print("TRAINING COMPLETED")
        print("="*60 + "\n")
        
        return self.history

    def evaluate(self, test_data, batch_size=32):
        """
        Evaluate the model on the test dataset.
        
        Args:
            test_data (tuple): (img1_paths, img2_paths, labels)
            batch_size (int): Batch size for evaluation
        
        Returns:
            dict: Evaluation metric results
        """
        print("\nEvaluating model on test data...")
        test_img1 = np.array([self.dataset_loader.load_image(p) for p in test_data[0]])
        test_img2 = np.array([self.dataset_loader.load_image(p) for p in test_data[1]])
        test_labels = np.array(test_data[2]).astype(np.float32).reshape(-1, 1)

        results = self.model.evaluate(
            [test_img1, test_img2],
            test_labels,
            batch_size=batch_size,
            verbose=1
        )

        metric_names = self.model.metrics_names if hasattr(self.model, 'metrics_names') else []
        metric_results = {name: value for name, value in zip(metric_names, results)}
        print("Test metrics:", metric_results)
        return metric_results

    def save_model(self, name="siamese_model"):
        """
        Save trained model
        
        Args:
            name (str): Model name
            
        Returns:
            str: Path to saved model
        """
        model_path = os.path.join(
            self.model_dir,
            f"{name}_{self.training_timestamp}.h5"
        )
        
        self.model.save(model_path)
        print(f"\nModel saved to: {model_path}")
        
        return model_path

    def plot_training_history(self):
        """
        Plot training history
        
        Returns:
            None
        """
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot loss
        axes[0, 0].plot(self.history.history['loss'], label='Train Loss')
        axes[0, 0].plot(self.history.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Plot accuracy
        axes[0, 1].plot(self.history.history['accuracy'], label='Train Accuracy')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Val Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Plot AUC
        axes[1, 0].plot(self.history.history['auc'], label='Train AUC')
        axes[1, 0].plot(self.history.history['val_auc'], label='Val AUC')
        axes[1, 0].set_title('Model AUC')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Plot precision/recall
        axes[1, 1].plot(self.history.history['precision'], label='Train Precision')
        axes[1, 1].plot(self.history.history['recall'], label='Train Recall')
        axes[1, 1].set_title('Precision & Recall')
        axes[1, 1].set_ylabel('Score')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        # Save figure
        plot_path = os.path.join(
            self.output_dir,
            f"training_history_{self.training_timestamp}.png"
        )
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"\nTraining plot saved to: {plot_path}")
        
        plt.close()
    
    def save_training_config(self, config):
        """
        Save training configuration
        
        Args:
            config (dict): Training configuration
        """
        config_path = os.path.join(
            self.output_dir,
            f"training_config_{self.training_timestamp}.json"
        )
        
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)
        
        print(f"Training config saved to: {config_path}")
