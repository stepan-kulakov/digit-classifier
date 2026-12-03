# digit-classifier

A machine learning project in Python. It trains several scikit-learn models to recognize handwritten digits and compares how accurate they are.

## What it does

- Loads the built-in scikit-learn digits dataset: 1797 images of 8x8 pixels, 10 classes (digits 0-9)
- Splits it into a training set (80%) and a test set (20%) with the same share of every digit in both
- Trains and compares four models on the test set
- Prints a classification report for the best model
- Saves charts: sample images, a confusion matrix and examples of mistakes

## Results

| Model | Accuracy on the test set |
|---|---|
| KNN (k=3) | 0.986 |
| SVM (RBF kernel) | 0.992 |
| Random forest | 0.964 |
| Logistic regression | 0.958 |

The best model is the SVM with 99.2% accuracy: it made about 3 mistakes on 360 test images. The weakest digits are 1 and 8: the model sometimes predicts a 1 for other digits and misses some eights.

![Sample images](charts/samples.png)

![Confusion matrix](charts/confusion_matrix.png)

![Mistakes of the best model](charts/mistakes.png)

## Requirements

- Python 3.10 or newer
- scikit-learn and matplotlib (listed in `requirements.txt`)

## How to run (Windows, PowerShell)

```
git clone https://github.com/stepan-kulakov/digit-classifier.git
cd digit-classifier
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python classify.py
```

The dataset is included in scikit-learn, so nothing has to be downloaded.

## How it works

1. Every 8x8 image is turned into a row of 64 numbers (pixel brightness), which is the input of a model.
2. `train_test_split` separates the data into training and test sets. `stratify` keeps the share of each digit equal in both.
3. Each model learns from the training set and predicts the digits of the test set, which it has never seen.
4. Accuracy is the share of correct predictions. The confusion matrix shows which digits were mistaken for which.

## Project structure

| File | Purpose |
|---|---|
| `classify.py` | The whole program: data, models, evaluation, charts |
| `charts/` | The generated charts |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Keeps `.venv/` and `__pycache__/` out of Git |

## What I learned

- The machine learning workflow: split the data, train, predict, evaluate
- How KNN, SVM, random forest and logistic regression models differ
- Reading accuracy, a classification report and a confusion matrix
- Drawing charts with matplotlib
- Working with Git and GitHub