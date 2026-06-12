# Quick Start Guide

Get the Handwritten Verification System running in 5 minutes!

## Step 1: Install Dependencies (2 min)

```bash
# Navigate to project directory
cd project

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Validate Setup (1 min)

```bash
python validate_setup.py
```

Should see:
```
✅ SETUP VALID - Project is ready!
```

## Step 3: Create Sample Dataset (1 min)

**Option A: Use synthetic data (for testing)**

```bash
python create_sample_dataset.py
```

Creates synthetic handwriting-like images in `dataset/` folder.

**Option B: Use real handwriting**

Create folder structure:
```
dataset/
  person_1/
    sample1.jpg
    sample2.jpg
  person_2/
    sample1.jpg
    sample2.jpg
```

Add your handwritten samples as JPG/PNG images.

## Step 4: Train Model (5-10 min)

```bash
python training/train.py
```

**Output:**
- Trained model in `saved_models/`
- Metrics in `logs/`
- Training plots in `logs/`

## Step 5: Test Model (1 min)

```bash
python test_model.py
```

Runs test suite including:
- Image preprocessing
- Model loading
- Similarity computation
- Prediction logging
- Threshold adjustment

## Step 6: Run Web Application

```bash
streamlit run app/app.py
```

Opens in browser at: `http://localhost:8501`

**Features:**
- Upload two handwriting images
- View similarity score
- See prediction (same/different writer)
- Download results as JSON

---

## Common Issues & Solutions

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"

```bash
pip install -r requirements.txt
```

### Issue: "No trained model found"

```bash
python training/train.py
```

### Issue: Low accuracy results

1. **Add more data**: Create more samples per person
2. **Improve quality**: Use clearer handwriting images
3. **Train longer**: Increase epochs in `training/train.py`

### Issue: Memory issues during training

Reduce batch size in `training/train.py`:
```python
BATCH_SIZE = 16  # From 32
NUM_PAIRS = 1000  # From 2000
```

---

## Next Steps

After initial setup:

1. **Improve model**: Add more real handwriting data
2. **Fine-tune**: Adjust thresholds and parameters
3. **Deploy**: Use the web app for predictions
4. **Analyze**: Check logs for performance metrics

---

## File Descriptions

| File | Purpose |
|------|---------|
| `validate_setup.py` | Check project setup |
| `create_sample_dataset.py` | Generate sample images |
| `training/train.py` | Train the model |
| `test_model.py` | Test trained model |
| `app/app.py` | Web application |

---

## Project Structure Reference

```
project/
├── dataset/           → Your handwriting samples
├── saved_models/      → Trained models
├── logs/              → Training metrics
├── app/               → Web application
├── model/             → AI models
├── utils/             → Utilities
├── training/          → Training scripts
├── requirements.txt   → Dependencies
├── README.md          → Full documentation
├── QUICKSTART.md      → This file
├── validate_setup.py  → Setup validator
├── create_sample_dataset.py  → Sample creator
└── test_model.py      → Testing script
```

---

## Tips for Best Results

### Data Collection
- Use at least 5-10 samples per person
- Vary handwriting (different pens, papers, moods)
- Include both printed and cursive writing
- Ensure good image quality (clear, well-lit)

### Training
- Start with sample dataset to verify setup
- Then collect real handwriting data
- Train with 2000-5000 pairs for better results
- Monitor logs for overfitting

### Verification
- Use consistent threshold (default 0.5 works well)
- Compare images of similar quality
- For critical decisions, verify with multiple samples
- Check confidence scores

---

## Troubleshooting Checklist

- [ ] Python 3.8+ installed
- [ ] Virtual environment activated
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Dataset folder structure created
- [ ] Dataset contains at least 10 images
- [ ] Model trained successfully
- [ ] Test script passes
- [ ] Web app starts without errors

---

**Need more help?** See the full [README.md](README.md) for comprehensive documentation.

Good luck! 🚀
