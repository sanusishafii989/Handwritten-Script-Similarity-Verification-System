# Complete File Structure Reference

## Project Directory Tree

```
project/
│
├── 📂 app/
│   ├── __init__.py               ← Package initializer
│   └── app.py                    ← Streamlit web application (main UI)
│
├── 📂 model/
│   ├── __init__.py               ← Package initializer
│   ├── siamese_model.py          ← Siamese CNN architecture (core ML model)
│   └── inference.py              ← Prediction & verification logic
│
├── 📂 utils/
│   ├── __init__.py               ← Package initializer
│   ├── image_preprocessing.py    ← Image processing pipeline
│   ├── dataset_loader.py         ← Dataset management & loading
│   └── pair_generator.py         ← Training pair generation
│
├── 📂 training/
│   ├── __init__.py               ← Package initializer
│   ├── trainer.py                ← Training pipeline & callbacks
│   └── train.py                  ← Main training orchestration script
│
├── 📂 dataset/                   ← Your handwriting samples
│   ├── person1/
│   │   ├── sample1.jpg
│   │   └── sample2.jpg
│   ├── person2/
│   │   ├── sample1.jpg
│   │   └── sample2.jpg
│   └── ...
│
├── 📂 saved_models/              ← Trained Siamese models (generated after training)
│   └── siamese_handwriting_model_*.h5
│
├── 📂 logs/                      ← Training metrics & logs (generated after training)
│   ├── training_history_*.png    ← Training visualization plots
│   ├── training_config_*.json    ← Training configuration record
│   ├── tensorboard_*/            ← TensorBoard event files
│   └── predictions.jsonl         ← Prediction audit log
│
├── 📄 config.py                  ← Central configuration file (EDIT THIS)
├── 📄 requirements.txt           ← Python dependencies
├── 📄 train.py                   ← Quick training entry point
├── 📄 app.py                     ← Quick app launcher entry point
├── 📄 test_model.py              ← Comprehensive testing suite
├── 📄 validate_setup.py          ← Setup validation checker
├── 📄 create_sample_dataset.py   ← Synthetic dataset generator
│
├── 📄 README.md                  ← Complete documentation (START HERE)
├── 📄 QUICKSTART.md              ← 5-minute setup guide (READ THIS FIRST)
├── 📄 ARCHITECTURE_GUIDE.md      ← Detailed technical architecture
├── 📄 PROJECT_COMPLETION_SUMMARY.md ← What was built
├── 📄 FILE_STRUCTURE_REFERENCE.md   ← This file
│
└── 📄 .gitignore                 ← Git ignore configuration
```

---

## File Type Legend

| Symbol | Meaning |
|--------|---------|
| 📂 | Directory/Folder |
| 📄 | Python file (.py) |
| 📋 | Documentation (.md) |
| 🔧 | Configuration file |

---

## Detailed File Descriptions

### Core ML Components

#### `model/siamese_model.py` (750+ lines)
**Purpose**: Siamese CNN architecture
**Key Classes**:
- `SiameseNetwork`: Main model builder
- `CosineSimilarityMetric`: Custom Keras metric

**Functions**:
- `build_base_network()`: Shared feature extractor
- `build_siamese_model()`: Two-branch comparison network
- `get_embedding()`: Extract feature vector from image
- `predict_similarity()`: Compute similarity score

**Usage**:
```python
from model.siamese_model import SiameseNetwork
siamese = SiameseNetwork()
model = siamese.build_siamese_model()
```

#### `model/inference.py` (400+ lines)
**Purpose**: Prediction and verification
**Key Classes**:
- `HandwritingVerifier`: Main verification engine
- `PredictionLogger`: Audit trail logging

**Functions**:
- `verify()`: Compare two image files
- `verify_arrays()`: Compare image arrays
- `compute_similarity()`: Get similarity score
- `set_similarity_threshold()`: Adjust decision boundary

**Usage**:
```python
from model.inference import HandwritingVerifier
verifier = HandwritingVerifier(model_path, preprocessor)
result = verifier.verify('image1.jpg', 'image2.jpg')
```

### Utility Components

#### `utils/image_preprocessing.py` (350+ lines)
**Purpose**: Image processing pipeline
**Key Class**: `ImagePreprocessor`

**Methods**:
- `preprocess()`: Complete pipeline for file
- `preprocess_array()`: Pipeline for array
- `convert_to_grayscale()`: RGB to grayscale
- `remove_noise()`: Bilateral/morphology/gaussian filtering
- `apply_thresholding()`: Otsu/adaptive thresholding
- `normalize_image()`: Scale to 0-1
- `standardize_image()`: Z-score normalization

**Usage**:
```python
from utils.image_preprocessing import ImagePreprocessor
preprocessor = ImagePreprocessor(target_size=128)
processed = preprocessor.preprocess('image.jpg')
```

#### `utils/dataset_loader.py` (350+ lines)
**Purpose**: Dataset management
**Key Classes**:
- `DatasetLoader`: Load folder-based datasets
- `BatchGenerator`: Generate batches

**Methods**:
- `load_dataset()`: Load entire dataset
- `get_person_samples()`: Get images for person
- `load_person_samples()`: Load and preprocess samples
- `get_dataset_stats()`: Statistics reporting

**Usage**:
```python
from utils.dataset_loader import DatasetLoader
dataset = DatasetLoader('./dataset')
dataset.print_dataset_info()
```

#### `utils/pair_generator.py` (300+ lines)
**Purpose**: Training pair generation
**Key Class**: `PairGenerator`

**Methods**:
- `generate_pairs()`: Create positive and negative pairs
- `generate_triplets()`: Create anchor/positive/negative triplets
- `load_pair_batch()`: Load batches of pairs
- `get_pair_stats()`: Statistics on pairs

**Usage**:
```python
from utils.pair_generator import PairGenerator
generator = PairGenerator(dataset)
img1, img2, labels = generator.generate_pairs(num_pairs=2000)
```

### Training Components

#### `training/trainer.py` (500+ lines)
**Purpose**: Training pipeline
**Key Class**: `SiameseTrainer`

**Methods**:
- `prepare_training_data()`: Data preparation
- `compile_model()`: Model compilation
- `train()`: Main training loop
- `evaluate()`: Test set evaluation
- `save_model()`: Model persistence
- `plot_training_history()`: Visualization
- `save_training_config()`: Configuration logging

**Usage**:
```python
from training.trainer import SiameseTrainer
trainer = SiameseTrainer(model, dataset)
history = trainer.train(train_data, val_data)
```

#### `training/train.py` (150+ lines)
**Purpose**: Training orchestration
**Main Function**: `main()`

**Workflow**:
1. Load dataset
2. Build model
3. Initialize trainer
4. Prepare data
5. Train model
6. Evaluate
7. Save results

**Usage**:
```bash
python training/train.py
```

### Application Components

#### `app/app.py` (550+ lines)
**Purpose**: Streamlit web application
**Key Functions**:
- `load_model_and_preprocessor()`: Model loading
- `process_uploaded_image()`: Image handling
- `display_result()`: Result visualization
- `main()`: App main function

**Features**:
- Image upload interface
- Real-time preview
- Similarity scoring
- Result download
- Settings panel

**Usage**:
```bash
streamlit run app/app.py
```

### Utility Scripts

#### `test_model.py` (400+ lines)
**Purpose**: Comprehensive testing
**Tests**:
- Image preprocessing
- Model loading
- Similarity computation
- Prediction logging
- Threshold adjustment

**Usage**:
```bash
python test_model.py
```

#### `validate_setup.py` (300+ lines)
**Purpose**: Setup validation
**Checks**:
- Python version
- Package installation
- Directory structure
- File existence
- Dataset integrity
- Model availability

**Usage**:
```bash
python validate_setup.py
```

#### `create_sample_dataset.py` (150+ lines)
**Purpose**: Generate test data
**Functions**:
- `create_sample_handwriting()`: Synthetic image generation
- `main()`: Dataset creation

**Usage**:
```bash
python create_sample_dataset.py
```

### Configuration Files

#### `config.py` (300+ lines)
**Purpose**: Centralized configuration
**Sections**:
- Dataset configuration
- Preprocessing settings
- Model parameters
- Training hyperparameters
- Inference settings
- Application settings
- Directory paths
- Advanced options

**Usage**:
```python
from config import TRAINING_CONFIG
batch_size = TRAINING_CONFIG['batch_size']
```

#### `requirements.txt` (30+ lines)
**Purpose**: Python dependencies
**Includes**:
- TensorFlow 2.13
- OpenCV
- NumPy
- Streamlit
- Scikit-learn
- Matplotlib
- And more...

**Usage**:
```bash
pip install -r requirements.txt
```

### Documentation Files

#### `README.md` (500+ lines)
**Sections**:
- Project overview
- Architecture explanation
- Installation guide
- Usage instructions
- Configuration options
- Troubleshooting
- Use cases
- References

**Read for**: Complete understanding

#### `QUICKSTART.md` (150+ lines)
**Sections**:
- 5-minute setup
- Step-by-step instructions
- Common issues
- Project structure
- File descriptions
- Tips for best results

**Read for**: Quick getting started

#### `ARCHITECTURE_GUIDE.md` (400+ lines)
**Sections**:
- System overview
- Component architecture
- Design decisions
- Data flow walkthrough
- Performance analysis
- Error handling
- Future enhancements

**Read for**: Technical deep dive

#### `PROJECT_COMPLETION_SUMMARY.md` (200+ lines)
**Sections**:
- What was built
- Project statistics
- Getting started
- Key features
- What you can do now
- System requirements
- Performance expectations

**Read for**: Project overview

#### `FILE_STRUCTURE_REFERENCE.md` (This file)
**Sections**:
- Directory tree
- File descriptions
- Usage examples
- Key components
- Quick reference

**Read for**: File navigation

#### `.gitignore` (50+ lines)
**Purpose**: Git version control
**Includes**:
- Python cache
- Virtual environments
- IDE files
- Model files
- Logs
- Temporary files

**Usage**: Automatic with git

---

## Size Reference

```
Core ML Code:        ~1500 lines
Training Code:       ~700 lines
Application Code:    ~550 lines
Utilities:           ~1000 lines
Test/Validation:     ~700 lines
Documentation:       ~1200 lines
─────────────────────────────
TOTAL:               ~5650 lines

Model Size:          ~10-15 MB
App Size (code):     ~200 KB
Doc Size:            ~100 KB
```

---

## Module Dependencies

```
Entry Points:
  app.py ──→ streamlit run app/app.py
  train.py ──→ training/train.py

Web App:
  app/app.py
    ├── model/inference.py
    ├── utils/image_preprocessing.py
    └── model/siamese_model.py

Training:
  training/train.py
    ├── training/trainer.py
    ├── model/siamese_model.py
    ├── utils/dataset_loader.py
    ├── utils/pair_generator.py
    └── utils/image_preprocessing.py

Testing:
  test_model.py
    ├── model/inference.py
    ├── utils/image_preprocessing.py
    └── model/siamese_model.py
```

---

## Quick File Lookup

### "I want to..."

| Task | File(s) |
|------|---------|
| Train model | `training/train.py` |
| Run web app | `app/app.py` |
| Test system | `test_model.py` |
| Create sample data | `create_sample_dataset.py` |
| Validate setup | `validate_setup.py` |
| Change parameters | `config.py` |
| Understand architecture | `ARCHITECTURE_GUIDE.md` |
| Get started quickly | `QUICKSTART.md` |
| Read full docs | `README.md` |
| Understand code structure | `FILE_STRUCTURE_REFERENCE.md` |
| Add preprocessing | `utils/image_preprocessing.py` |
| Modify model | `model/siamese_model.py` |
| Custom training | `training/trainer.py` |
| Add inference | `model/inference.py` |

---

## Development Workflow

### For ML Engineers
1. Modify: `model/siamese_model.py`
2. Update: `training/trainer.py`
3. Test: `test_model.py`
4. Train: `python train.py`

### For Data Scientists
1. Add data: `dataset/`
2. Check: `utils/dataset_loader.py`
3. Generate pairs: `utils/pair_generator.py`
4. Analyze: `logs/` directory

### For Frontend Developers
1. Modify: `app/app.py`
2. Update: `config.py` (settings)
3. Test: `python app.py`

### For DevOps/Deployment
1. Check: `requirements.txt`
2. Validate: `validate_setup.py`
3. Build: `docker` (create Dockerfile)
4. Deploy: `saved_models/`

---

## File Checklist

Before running:
- [ ] `requirements.txt` - All dependencies listed
- [ ] `config.py` - Configuration validated
- [ ] `dataset/` - Sample data added or created

After setup:
- [ ] `validate_setup.py` - Run successfully
- [ ] `create_sample_dataset.py` - Test data created
- [ ] `test_model.py` - Tests pass

Before deployment:
- [ ] `training/train.py` - Model trained
- [ ] `saved_models/` - Model saved
- [ ] `test_model.py` - All tests pass
- [ ] `app/app.py` - App runs without errors

---

**Last Updated**: 2026-05-17
**Total Files**: 30+
**Total Lines**: 5650+
**Status**: ✅ Production Ready
