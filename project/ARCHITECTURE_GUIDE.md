# Architecture Guide

Comprehensive explanation of the system architecture, design decisions, and implementation details.

## System Overview

The Handwritten Verification System is a complete machine learning pipeline that:

1. **Collects** handwriting samples from users
2. **Preprocesses** images for optimal feature extraction
3. **Trains** a Siamese CNN on pairs of samples
4. **Predicts** similarity between new handwriting samples
5. **Serves** predictions through a web interface

## Component Architecture

### 1. Data Pipeline

```
Raw Images
    ↓
[Image Preprocessing]
    ├─ Grayscale conversion
    ├─ Noise removal (bilateral filter)
    ├─ Resizing to 128×128
    ├─ Normalization (0-1)
    ├─ Standardization (z-score)
    └─ Channel expansion (1 channel)
    ↓
Preprocessed Images (128×128×1)
    ↓
[Pair Generation]
    ├─ Positive pairs (same person)
    └─ Negative pairs (different people)
    ↓
Training Pairs
```

### 2. Model Architecture

#### Base Network (Shared Across Both Branches)

```
Input: (128, 128, 1)
    ↓
[Conv Block 1: 32 filters]
    ├─ Conv (3×3, ReLU)
    ├─ BatchNorm
    ├─ Conv (3×3, ReLU)
    ├─ BatchNorm
    ├─ MaxPool (2×2)
    └─ Dropout (0.25)
    ↓
[Conv Block 2: 64 filters]
    ├─ Conv (3×3, ReLU)
    ├─ BatchNorm
    ├─ Conv (3×3, ReLU)
    ├─ BatchNorm
    ├─ MaxPool (2×2)
    └─ Dropout (0.25)
    ↓
[Conv Block 3: 128 filters]
    ├─ Conv (3×3, ReLU)
    ├─ BatchNorm
    ├─ Conv (3×3, ReLU)
    ├─ BatchNorm
    ├─ MaxPool (2×2)
    └─ Dropout (0.25)
    ↓
[Conv Block 4: 256 filters]
    ├─ Conv (3×3, ReLU)
    ├─ BatchNorm
    ├─ MaxPool (2×2)
    └─ Dropout (0.25)
    ↓
[Global Average Pooling]
    ↓
[Dense Layer: 256 units]
    ├─ Dense (ReLU)
    ├─ BatchNorm
    └─ Dropout (0.5)
    ↓
[Embedding Layer: 128 units]
    └─ No activation
    ↓
[L2 Normalization]
    ↓
Output: (128,)  [Normalized Embedding Vector]
```

#### Siamese Network (Training/Inference)

```
Image 1 (128×128×1)  ────┐
                         ├──→ [Shared Base Network] → Embedding 1
Image 2 (128×128×1)  ────┤
                         └──→ [Shared Base Network] → Embedding 2
                              
Embedding 1 ─┐
             ├──→ [Cosine Similarity] → [Sigmoid] → Output (0-1)
Embedding 2 ─┘
```

### 3. Training Pipeline

```
[Data Preparation]
    └─ Load dataset
    └─ Generate pairs
    └─ Split into train/val/test
    ↓
[Model Compilation]
    └─ Optimizer: Adam (lr=0.0001)
    └─ Loss: Binary Crossentropy
    └─ Metrics: Accuracy, AUC, Precision, Recall
    ↓
[Training Loop]
    └─ For each epoch:
       ├─ Batch preparation
       ├─ Forward pass (both images)
       ├─ Loss computation
       ├─ Backward pass
       ├─ Weight updates
       ├─ Validation evaluation
       └─ Callback triggers
    ↓
[Callbacks Active During Training]
    ├─ ModelCheckpoint (save best model)
    ├─ EarlyStopping (prevent overfitting)
    ├─ ReduceLROnPlateau (adaptive learning rate)
    └─ TensorBoard (monitoring)
    ↓
[Post-Training]
    ├─ Test evaluation
    ├─ Metrics logging
    ├─ Plot generation
    └─ Model saving
```

### 4. Inference Pipeline

```
Image 1 ──┐
          ├──→ [Preprocess] ──┐
Image 2 ──┘                   │
                              ├──→ [Load Base Network]
                              │
                    ┌─────────┴─────────┐
                    ↓                   ↓
            [Extract Embedding 1] [Extract Embedding 2]
                    ↓                   ↓
            Embedding Vector 1   Embedding Vector 2
                    ↓                   ↓
            [Cosine Similarity]←───────┘
                    ↓
            Similarity Score (0-1)
                    ↓
            [Compare with Threshold]
                    ↓
            Prediction: Same/Different Writer
```

## Design Decisions

### 1. Why Siamese Network?

| Aspect | Benefit |
|--------|---------|
| **Shared Weights** | Forces same feature extraction for both inputs |
| **Metric Learning** | Learns meaningful embeddings |
| **One-Shot Learning** | Works with few samples per person |
| **Efficiency** | Single network processes both images |
| **Scalability** | Can compare against many reference samples |

### 2. Why Binary Cross Entropy Loss?

- Treats similarity as binary classification (same/different)
- Well-suited for metric learning
- Stable training
- Easy interpretation (0-1 range)

### 3. Why Cosine Similarity?

- Measures angle between embedding vectors
- Invariant to scaling
- Values in [-1, 1] (converted to [0, 1] with sigmoid)
- Efficient computation
- Standard in metric learning

### 4. Why L2 Normalization?

- Ensures embeddings lie on unit sphere
- Makes cosine similarity well-defined
- Improves convergence
- Stabilizes training

### 5. Why Batch Normalization?

- Reduces internal covariate shift
- Allows higher learning rates
- Acts as regularization
- Improves convergence speed

### 6. Why Dropout?

- Prevents overfitting (main goal)
- Acts as ensemble average at test time
- Especially important with small datasets
- Rates (0.25-0.5) chosen empirically

## Data Flow Walkthrough

### Training Example

```
Dataset Structure:
  person1/ → [img1, img2, img3]
  person2/ → [img1, img2, img3]

↓ Pair Generation

Positive Pairs:
  (person1_img1, person1_img2) → label: 1
  (person1_img2, person1_img3) → label: 1
  (person2_img1, person2_img2) → label: 1
  ...

Negative Pairs:
  (person1_img1, person2_img1) → label: 0
  (person1_img2, person2_img3) → label: 0
  ...

↓ Preprocessing

Input:  Raw image (various sizes)
  ├─ Grayscale
  ├─ Denoise
  ├─ Resize to 128×128
  ├─ Normalize to [0, 1]
  ├─ Standardize (μ=0, σ=1)
  └─ Expand dimensions

Output: (128, 128, 1) normalized image

↓ Training Batch

Batch Size: 32 pairs
Image 1 Batch: (32, 128, 128, 1)
Image 2 Batch: (32, 128, 128, 1)
Label Batch:   (32,)  [0s and 1s]

↓ Forward Pass

Pass Image 1 → Base Network → Embedding 1: (32, 128)
Pass Image 2 → Base Network → Embedding 2: (32, 128)

Cosine Similarity: (32,) scores
Sigmoid Activation: (32,) probabilities [0, 1]

↓ Loss Computation

Binary Crossentropy:
  Loss = -[y * log(pred) + (1-y) * log(1-pred)]
  Average over batch

↓ Backward Pass

Gradients computed for all parameters
Weights updated using Adam optimizer

↓ Validation

Same process, but:
  - No weight updates
  - Metrics accumulated
  - Early stopping check
```

### Inference Example

```
User uploads:
  Image 1: "exam_paper.jpg"
  Image 2: "exam_script.jpg"

↓ Preprocessing

Load and preprocess both images
  → (128, 128, 1) normalized arrays

↓ Embedding Extraction

Image 1 → Base Network → Embedding 1: (128,)
Image 2 → Base Network → Embedding 2: (128,)

↓ Similarity Computation

Cosine Similarity = (Embedding 1 · Embedding 2) / (||E1|| × ||E2||)
Value range: [-1, 1]

↓ Conversion to Probability

Output = (Similarity + 1) / 2
Value range: [0, 1]

↓ Decision

threshold = 0.5 (user configurable)
  if Output > 0.5:
    Prediction = "SAME WRITER"
  else:
    Prediction = "DIFFERENT WRITER"

confidence = |Output - threshold| × 100

↓ Result

{
  "similarity_score": 0.7823,
  "similarity_percentage": 78.23,
  "is_same_writer": true,
  "prediction": "SAME WRITER",
  "confidence": 28.23
}
```

## Module Dependencies

```
Application Layer (app.py)
    ↓
Inference Module (model/inference.py)
    ├─ Siamese Model (model/siamese_model.py)
    ├─ Image Preprocessing (utils/image_preprocessing.py)
    └─ Prediction Logging

Training Layer (training/train.py)
    ↓
Trainer (training/trainer.py)
    ├─ Siamese Model (model/siamese_model.py)
    ├─ Dataset Loader (utils/dataset_loader.py)
    ├─ Pair Generator (utils/pair_generator.py)
    └─ Image Preprocessing (utils/image_preprocessing.py)

Utilities (utils/)
    ├─ image_preprocessing.py
    ├─ dataset_loader.py
    └─ pair_generator.py

Core Components (model/)
    ├─ siamese_model.py
    └─ inference.py
```

## Performance Considerations

### Memory Usage

```
Typical memory consumption:
  - Base model: ~10-15 MB
  - Batch (32 pairs): ~8 MB
  - Full training: ~100-200 MB

GPU Memory (4GB minimum):
  - Model: 15 MB
  - Batch: 8 MB
  - Gradients: 15 MB
  - Overhead: ~50 MB
  Total: ~100 MB (well within limits)
```

### Computation Time

```
Per Image:
  - Preprocessing: 10-20 ms
  - Inference: 5-10 ms
  - Total: ~20-30 ms

Per Pair Comparison:
  - Total time: ~40-60 ms

Batch Training (32 pairs):
  - Forward pass: 100-200 ms
  - Backward pass: 100-200 ms
  - Total: ~300-500 ms per batch
```

### Scalability

```
Training:
  - Small (100 pairs): ~2 minutes
  - Medium (1000 pairs): ~10 minutes
  - Large (5000 pairs): ~50 minutes

Inference:
  - Single: ~30 ms
  - Batch (100): ~3 seconds
  - Real-time suitable: ✅
```

## Error Handling & Validation

### Input Validation

```python
# Image checks
- File exists?
- Valid format? (JPG, PNG, BMP)
- Loadable? (no corruption)
- Reasonable size? (not too large)

# Dataset checks
- Folder exists?
- Contains person folders?
- Contains images?
- At least 2 persons?
- At least 2 samples per person?

# Model checks
- File exists?
- Not corrupted?
- Compatible with TensorFlow?
```

### Error Recovery

```
Graceful degradation:
- Missing image → Skip with warning
- Corrupt model → Suggest retraining
- OOM error → Reduce batch size
- GPU not available → Fall back to CPU
```

## Future Enhancements

1. **Transfer Learning**: Use pre-trained MobileNetV2
2. **Data Augmentation**: Rotation, scaling, brightness
3. **Attention Mechanisms**: Focus on important regions
4. **Triplet Loss**: Alternative to binary cross-entropy
5. **Ensemble Models**: Multiple networks for robustness
6. **Mobile Deployment**: TensorFlow Lite for mobile
7. **Real-time Comparison**: Video stream processing
8. **Database Integration**: Store and retrieve samples

---

**System designed for clarity, efficiency, and educational value.**

Last Updated: 2026-05-17
