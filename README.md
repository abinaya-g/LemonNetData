# TinyLemonNet: repeated-run artefacts

Quality and defect classification of lemon images with a depthwise-separable CNN (8,618 parameters) and INT8 TFLite export.

- `LemonFruit_TinyML_Kaggle_Colab_Implementation-new.ipynb` (already in the repository): primary run.
- `scripts/repeated_runs_kaggle.py`: repeated runs (5 seeds, 5 re-splits, 5 similarity-grouped folds), near-duplicate audit, external evaluation, error gallery, device proxies.
- `results/`: results.json, per-run prediction files, figures.
- `models/`: Keras model and float / INT8 TFLite files of the first repeated run.

Environment: Python 3.13, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.1.3, scikit-learn 1.6.1, SciPy 1.16.3.
