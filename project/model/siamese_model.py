"""
Siamese Convolutional Neural Network Architecture
Lightweight model optimized for handwritten verification
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import numpy as np


class SiameseNetwork:
    """
    Siamese Convolutional Neural Network for handwritten verification.
    Uses shared weights to extract features from two images and compare them.
    """
    
    def __init__(self, input_shape=(128, 128, 1), embedding_dim=128):
        """
        Initialize Siamese Network
        
        Args:
            input_shape (tuple): Input image shape (height, width, channels)
            embedding_dim (int): Dimension of embedding vectors
        """
        self.input_shape = input_shape
        self.embedding_dim = embedding_dim
        self.model = None
        self.base_model = None
    
    def build_base_network(self):
        """
        Build the base CNN network (shared between both branches)
        Uses lightweight architecture optimized for low-end GPUs
        
        Returns:
            Model: Base network
        """
        inputs = layers.Input(shape=self.input_shape, name='base_input')
        
        # Block 1: Initial convolution
        x = layers.Conv2D(
            32, kernel_size=(3, 3), activation='relu',
            padding='same', name='conv1_1'
        )(inputs)
        x = layers.BatchNormalization(name='bn1_1')(x)
        x = layers.Conv2D(
            32, kernel_size=(3, 3), activation='relu',
            padding='same', name='conv1_2'
        )(x)
        x = layers.BatchNormalization(name='bn1_2')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name='pool1')(x)
        x = layers.Dropout(0.25, name='dropout1')(x)
        
        # Block 2: Feature extraction
        x = layers.Conv2D(
            64, kernel_size=(3, 3), activation='relu',
            padding='same', name='conv2_1'
        )(x)
        x = layers.BatchNormalization(name='bn2_1')(x)
        x = layers.Conv2D(
            64, kernel_size=(3, 3), activation='relu',
            padding='same', name='conv2_2'
        )(x)
        x = layers.BatchNormalization(name='bn2_2')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name='pool2')(x)
        x = layers.Dropout(0.25, name='dropout2')(x)
        
        # Block 3: Deep feature extraction
        x = layers.Conv2D(
            128, kernel_size=(3, 3), activation='relu',
            padding='same', name='conv3_1'
        )(x)
        x = layers.BatchNormalization(name='bn3_1')(x)
        x = layers.Conv2D(
            128, kernel_size=(3, 3), activation='relu',
            padding='same', name='conv3_2'
        )(x)
        x = layers.BatchNormalization(name='bn3_2')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name='pool3')(x)
        x = layers.Dropout(0.25, name='dropout3')(x)
        
        # Block 4: Final feature extraction
        x = layers.Conv2D(
            256, kernel_size=(3, 3), activation='relu',
            padding='same', name='conv4_1'
        )(x)
        x = layers.BatchNormalization(name='bn4_1')(x)
        x = layers.MaxPooling2D(pool_size=(2, 2), name='pool4')(x)
        x = layers.Dropout(0.25, name='dropout4')(x)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D(name='gap')(x)
        
        # Dense layers for embedding
        x = layers.Dense(256, activation='relu', name='dense1')(x)
        x = layers.BatchNormalization(name='bn_dense1')(x)
        x = layers.Dropout(0.5, name='dropout_dense1')(x)
        
        x = layers.Dense(
            self.embedding_dim, activation=None, name='embedding'
        )(x)
        
        # L2 normalization of embedding
        outputs = layers.Lambda(
            lambda x: tf.nn.l2_normalize(x, axis=1), name='l2_norm'
        )(x)
        
        model = Model(inputs=inputs, outputs=outputs, name='base_network')
        
        return model
    
    def build_siamese_model(self):
        """
        Build complete Siamese network with two branches
        
        Returns:
            Model: Siamese model that takes two images as input
        """
        # Build base network
        self.base_model = self.build_base_network()
        
        # Input layers for two images
        img1_input = layers.Input(shape=self.input_shape, name='image_1')
        img2_input = layers.Input(shape=self.input_shape, name='image_2')
        
        # Pass both images through shared base network
        embedding1 = self.base_model(img1_input)
        embedding2 = self.base_model(img2_input)
        
        # Calculate cosine similarity
        similarity = layers.Dot(axes=1, normalize=True, name='cosine_similarity')(
            [embedding1, embedding2]
        )
        
        # Sigmoid to convert to 0-1 range (for binary classification)
        # Similarity ranges from -1 to 1, sigmoid converts to 0-1
        outputs = layers.Lambda(
            lambda x: (x + 1) / 2, name='similarity_score'
        )(similarity)
        
        model = Model(
            inputs=[img1_input, img2_input],
            outputs=outputs,
            name='siamese_network'
        )
        
        self.model = model
        return model
    
    def build_embedding_model(self):
        """
        Build model for extracting embeddings from single images
        
        Returns:
            Model: Model that outputs embeddings
        """
        if self.base_model is None:
            self.build_siamese_model()
        
        return self.base_model
    
    def compile(self, optimizer='adam', loss='binary_crossentropy', metrics=None):
        """
        Compile the Siamese network
        
        Args:
            optimizer (str or Optimizer): Optimizer to use
            loss (str or Loss): Loss function
            metrics (list): Metrics to track
        """
        if metrics is None:
            metrics = ['accuracy', 'AUC']
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
    
    def get_model(self):
        """Get the Siamese model"""
        if self.model is None:
            self.build_siamese_model()
        return self.model
    
    def get_base_model(self):
        """Get the base network (for embeddings)"""
        if self.base_model is None:
            self.build_siamese_model()
        return self.base_model
    
    def get_embedding(self, image):
        """
        Extract embedding from a single image
        
        Args:
            image (numpy.ndarray): Image array (shape: (height, width, 1))
            
        Returns:
            numpy.ndarray: Embedding vector
        """
        if self.base_model is None:
            self.build_siamese_model()
        
        # Add batch dimension if needed
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
        
        embedding = self.base_model.predict(image, verbose=0)
        return embedding
    
    def get_embeddings_batch(self, images):
        """
        Extract embeddings from a batch of images
        
        Args:
            images (numpy.ndarray): Batch of images (shape: (batch_size, height, width, 1))
            
        Returns:
            numpy.ndarray: Batch of embeddings
        """
        if self.base_model is None:
            self.build_siamese_model()
        
        embeddings = self.base_model.predict(images, verbose=0)
        return embeddings
    
    def predict_similarity(self, image1, image2):
        """
        Predict similarity between two images
        
        Args:
            image1 (numpy.ndarray): First image
            image2 (numpy.ndarray): Second image
            
        Returns:
            float: Similarity score (0-1)
        """
        if self.model is None:
            self.build_siamese_model()
        
        # Add batch dimension
        img1 = np.expand_dims(image1, axis=0)
        img2 = np.expand_dims(image2, axis=0)
        
        similarity = self.model.predict([img1, img2], verbose=0)[0][0]
        return float(similarity)
    
    def summary(self):
        """Print model summary"""
        if self.model is not None:
            self.model.summary()
        else:
            print("Model not built yet. Call build_siamese_model() first.")


class CosineSimilarityMetric(keras.metrics.Metric):
    """Custom metric for cosine similarity"""
    
    def __init__(self, name="cosine_similarity", **kwargs):
        super(CosineSimilarityMetric, self).__init__(name=name, **kwargs)
        self.similarity = self.add_weight(
            name="similarity", initializer="zeros"
        )
    
    def update_state(self, y_true, y_pred, sample_weight=None):
        # Similarity predictions
        y_pred = tf.cast(y_pred, tf.float32)
        similarity = y_pred
        self.similarity.assign_add(tf.reduce_mean(similarity))
    
    def result(self):
        return self.similarity


def create_siamese_network(input_shape=(128, 128, 1), embedding_dim=128):
    """
    Convenience function to create and build Siamese network
    
    Args:
        input_shape (tuple): Input image shape
        embedding_dim (int): Embedding dimension
        
    Returns:
        tuple: (Model, base_model)
    """
    siamese = SiameseNetwork(input_shape=input_shape, embedding_dim=embedding_dim)
    model = siamese.build_siamese_model()
    
    return model, siamese
