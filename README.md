# Handwriting Verification System Using a Siamese CNN

An offline system that uses a Siamese Convolutional Neural Network to compare two handwriting samples and estimate whether the same person wrote them.

## Overview

The system is designed for handwriting verification, particularly in educational settings. For example, an invigilator can compare a student's practice (Expo) paper with their exam script to help detect possible cheating.

**Key features**

- Works completely offline
- Designed for low-end GPUs (4 GB memory)
- Lightweight architecture with fast inference
- Streamlit web interface
- Similarity scores and confidence values
- Prediction logging for audit trails

## System Architecture

```
Input Images (128×128×1)
        ↓
   [Shared CNN]
   - Conv Block 1 (32 filters)
   - Conv Block 2 (64 filters)
   - Conv Block 3 (128 filters)
   - Conv Block 4 (256 filters)
   - Global Average Pooling
   - Dense Layer (256 units)
   - Embedding Layer (128 units)
   - L2 Normalization
        ↓
  [Similarity Comparison]
   - Cosine Similarity
   - Sigmoid Activation
        ↓
  [Output: Similarity Score, 0 to 1]
```

### Why a Siamese Network?

- **Few-shot verification:** works with few samples per writer
- **Metric learning:** places similar handwriting close together and different handwriting far apart
- **Lightweight:** the two branches share one set of weights
- **Established approach:** widely used for face, signature and handwriting verification

## Project Structure

```
project/
├── app/
│   ├── __init__.py
│   └── app.py                  # Streamlit web application
├── model/
│   ├── __init__.py
│   ├── siamese_model.py        # Network architecture
│   └── inference.py            # Prediction and verification logic
├── utils/
│   ├── __init__.py
│   ├── image_preprocessing.py  # Image processing pipeline
│   ├── dataset_loader.py       # Dataset loading utilities
│   └── pair_generator.py       # Training pair generation
├── training/
│   ├── __init__.py
│   ├── trainer.py              # Training pipeline and callbacks
│   └── train.py                # Main training script
├── dataset/                    # One folder per writer
│   ├── person1/
│   │   ├── sample1.jpg
│   │   └── sample2.jpg
│   └── person2/
│       ├── sample1.jpg
│       └── sample2.jpg
├── saved_models/               # Trained models
├── logs/                       # Training logs and metrics
├── requirements.txt            # Python dependencies
├── train.py                    # Quick training entry point
├── test_model.py               # Model testing script
├── app.py                      # Quick app entry point
└── README.md
```

## Quick Start

### 1. Installation

**Prerequisites:** Python 3.8 or later, and pip. A virtual environment is recommended.

```bash
cd project

python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Prepare the Dataset

Create one folder per writer and add their handwriting images.

```bash
mkdir -p dataset/person1 dataset/person2
```

| Requirement | Details |
|---|---|
| Format | JPG, PNG or BMP |
| Quality | Clear handwriting |
| Size | Any (resized to 128×128) |
| Samples per writer | At least 2 to 3 |

### 3. Train the Model

From the project root:

```bash
python training/train.py
```

Training covers pair generation, preprocessing, model training with early stopping, evaluation, metrics logging and visualization.

**Outputs**

- `saved_models/`: trained model (`.h5` file)
- `logs/`: training metrics and plots

### 4. Test the Model

```bash
python test_model.py
```

The tests cover image preprocessing, model loading, similarity computation, prediction logging and threshold adjustment.

### 5. Run the Web Application

```bash
streamlit run app/app.py
```

The application opens at `http://localhost:8501`.

## Usage

### Web Application

1. Start the app with `streamlit run app/app.py`.
2. Upload two handwriting samples.
3. Click **Compare Handwriting**.
4. View the results and download them if needed.

### Training from Python

```python
from training.trainer import SiameseTrainer
from model.siamese_model import SiameseNetwork
from utils.dataset_loader import DatasetLoader
from utils.pair_generator import PairGenerator

# Load dataset
dataset = DatasetLoader('./dataset', target_size=128)

# Build model
siamese = SiameseNetwork(input_shape=(128, 128, 1), embedding_dim=128)
model = siamese.build_siamese_model()

# Initialize trainer
trainer = SiameseTrainer(model, dataset)

# Prepare data
pair_gen = PairGenerator(dataset)
(train_data, val_data, test_data), bs = trainer.prepare_training_data(
    pair_gen, num_pairs=2000
)

# Train
history = trainer.train(train_data, val_data, epochs=50)
```

### Verification from Python

```python
from utils.image_preprocessing import ImagePreprocessor
from model.inference import HandwritingVerifier

preprocessor = ImagePreprocessor(target_size=128)
verifier = HandwritingVerifier(
    './saved_models/model.h5',
    preprocessor,
    similarity_threshold=0.5
)

result = verifier.verify('image1.jpg', 'image2.jpg')

print(f"Similarity: {result['similarity_percentage']}%")
print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']}%")
```

## Configuration

### Image Preprocessing (`utils/image_preprocessing.py`)

```python
# Denoising method: 'bilateral', 'morphology', 'gaussian'
image = preprocessor.remove_noise(image, method='bilateral')

# Thresholding: 'otsu', 'adaptive'
thresh = preprocessor.apply_thresholding(image, method='otsu')
```

### Model Architecture (`model/siamese_model.py`)

```python
# Number of filters in the convolutional layers
x = layers.Conv2D(32, kernel_size=(3, 3), activation='relu')(x)

# Embedding dimension
EMBEDDING_DIM = 128

# Dropout rate
x = layers.Dropout(0.25)(x)
```

### Training Parameters (`training/train.py`)

```python
NUM_PAIRS = 2000        # Total training pairs
EPOCHS = 50             # Number of epochs
BATCH_SIZE = 32         # Batch size
LEARNING_RATE = 0.0001  # Learning rate
```

### Similarity Threshold

The default is 0.5. Adjust it with the sidebar slider in the web app, or in code:

```python
verifier.set_similarity_threshold(0.6)  # Range: 0.0 to 1.0
```

## Understanding Results

| Output | Meaning |
|---|---|
| Similarity score | 0 to 1; higher means more alike |
| Same writer | Similarity is above the threshold |
| Different writer | Similarity is at or below the threshold |
| Confidence | 0 to 100%; how far the score is from the threshold |

A result is an estimate, not proof of identity or misconduct. It should be reviewed by a person before any action is taken.

## Evaluation and Performance

Training metrics are saved to `logs/`, including history plots, configuration files and TensorBoard logs.

| Metric | Definition |
|---|---|
| Loss | Binary cross-entropy |
| Accuracy | Proportion of correct predictions |
| AUC | Area under the ROC curve |
| Precision | TP / (TP + FP) |
| Recall (sensitivity) | TP / (TP + FN) |
| Specificity | TN / (TN + FP) |
| F1 score | 2 × (Precision × Recall) / (Precision + Recall) |

Performance depends on the amount of data, image quality, training duration and how similar the writers' styles are. Expected figures, to be confirmed on your own test data:

- Accuracy: 85 to 95%
- AUC: 0.9 or higher
- Inference time: under 100 ms per comparison

## Advanced Features

### One-to-Many Verification

```python
ref_samples = dataset_loader.load_person_samples(person_id=1)

scores = []
for ref_sample in ref_samples:
    result = verifier.verify_arrays(test_image, ref_sample)
    scores.append(result['similarity_percentage'])

avg_similarity = np.mean(scores)
```

### Handwriting Database

Add a writer by creating a new folder of images inside the database directory.

```python
from utils.dataset_loader import DatasetLoader

db = DatasetLoader('./database')

for person_id in db.persons.keys():
    samples = db.load_person_samples(person_id)
    for sample in samples:
        result = verifier.verify_arrays(test_image, sample)
```

### Batch Verification

```python
results = []
for img1_path, img2_path in image_pairs:
    results.append(verifier.verify(img1_path, img2_path))

# Proportion of pairs predicted as the same writer
same_writer_rate = sum(r['is_same_writer'] for r in results) / len(results)
```

## Troubleshooting

| Problem | Solution |
|---|---|
| "No trained model found" | Train the model: `python training/train.py` |
| Out of memory during training | Set `BATCH_SIZE = 16` and `NUM_PAIRS = 1000` |
| Low accuracy | Add more samples, improve image quality, train longer or adjust preprocessing |
| Streamlit app does not open | Run `pip install -r requirements.txt` |

For other issues, check the terminal output and `logs/`, and confirm the dataset structure and image quality. When reporting a bug, include the error message, steps to reproduce, Python version, operating system and dataset details.

## Privacy

- No data is sent to external servers.
- Models and data are stored locally.
- Prediction logging is optional.

## Dependencies

See `requirements.txt`. The main libraries are TensorFlow 2.13, OpenCV, NumPy, Streamlit and scikit-learn.

## Use Cases

- **Education:** exam invigilation and detecting proxy exams
- **Document verification:** handwriting and signature comparison, document forensics
- **Security:** identity verification, fraud detection and access control

## Future Improvements

- Collect more diverse samples, including different pens and paper types
- Experiment with network depth, embedding size and loss functions
- Test other denoising and thresholding methods

## References

- Koch, G., Zemel, R. and Salakhutdinov, R. (2015). Siamese Neural Networks for One-shot Image Recognition.
- Hadsell, R., Chopra, S. and LeCun, Y. (2006). Dimensionality Reduction by Learning an Invariant Mapping.

## License

Provided as-is for educational and research purposes.

---

Last updated: 17 May 2026
