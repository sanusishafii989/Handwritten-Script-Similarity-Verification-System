Title: Recovering a Handwritten-Script Model — a small restart, a big learning

Yesterday I learned the hard way how fragile a development environment can be. I was 15 minutes into a run when I accidentally restarted my machine — and when I came back, my Streamlit app and model training pipeline refused to start.

What broke
- Environment mismatches and a NumPy C-extension error: import failures like "No module named 'numpy.core._multiarray_umath'" caused TensorFlow and other packages to fail.

What I did
- Recreated a clean virtual environment using Python 3.11 and reinstalled pinned dependencies from `project/requirements.txt`.
- Upgraded packaging tools (`pip`, `setuptools`, `wheel`) and reinstalled all packages to ensure ABI compatibility.
- Verified imports and versions: NumPy 1.26.0, TensorFlow 2.14.0 — both now load cleanly.

What this project is
This repo contains a handwritten-script recognition prototype built with a Siamese-style model and utilities to load datasets, generate image pairs, and run quick experiments. The Streamlit app at [project/app/app.py](project/app/app.py) makes it easy to demo model predictions.

Key takeaways
- When C-extension import errors happen (NumPy/TensorFlow), recreating the venv and reinstalling matching wheels is the fastest path to recovery.
- Keep environment specs pinned (`project/requirements.txt`) and avoid committing virtual environments.
- Use a `.gitignore` to exclude large model artifacts and the `.venv` directory (I added one at the repo root).

If you want to explore the code or reproduce the steps, I can push this repo to GitHub (let me know the remote URL), or you can run it locally after activating the venv and running:

```
python -m pip install -r project/requirements.txt
python -m streamlit run project/app/app.py
```

Curious to hear your tips for resilience in ML projects — backups, Docker, or pinned hashes? #MachineLearning #MLOps #Python #TensorFlow #DeepLearning
