# Ensemble Learning for Facial Attribute Classification

A from-scratch implementation of three ensemble learning classifiers in Python, built for COSC 3P96 at Brock University. Models are trained and evaluated on the CelebA dataset to predict the "Smiling" facial attribute.

## Models

- **Decision Tree** — built with weighted information gain and majority vote leaf nodes
- **Random Forest** — bootstrap sampling with random feature subsets and majority voting across all trees
- **AdaBoost** — sequential boosting with decision stumps, weighted error, and alpha-based confidence scoring

## Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Decision Tree | 82.7% | 82.6% | 82.1% | 82.3% |
| Random Forest | 83.0% | 85.1% | 79.2% | 82.1% |
| AdaBoost | 83.6% | 84.6% | 81.4% | 83.0% |

## Visualizations

The script generates and saves the following plots:
- `MetricsComparison.png` — accuracy, precision, recall, and F1 across all three models
- `ConfusionMatrices.png` — confusion matrices for all models on the test set
- `TrainValAccuracy.png` — training vs validation accuracy to check for overfitting
- `RfErrorCurve.png` — random forest test error vs number of trees
- `AdaboostErrorCurve.png` — AdaBoost test error vs number of stumps
- `AdaboostAlphas.png` — stump weights over boosting rounds

## Requirements

- Python 3.x
- NumPy
- Matplotlib

```bash
pip install numpy matplotlib
```

## Dataset

Download the CelebA dataset attributes file (`list_attr_celeba.txt`) from the [CelebA dataset page](http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) and place it in the same directory as the script.

## Running

```bash
python Project_3.py
```

By default the script loads up to 10,000 samples and predicts the `Smiling` attribute. Both can be changed at the top of the `__main__` block.