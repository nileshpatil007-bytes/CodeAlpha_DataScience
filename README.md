# Iris Flower Classification

This project trains a logistic regression model to classify Iris flowers into
`Iris-setosa`, `Iris-versicolor`, and `Iris-virginica` using four measurements:

- Sepal length
- Sepal width
- Petal length
- Petal width

## Run

```powershell
python -m pip install -r requirements.txt
python iris_classifier.py
```

The script uses a stratified 80/20 train/test split, standardizes features, and
reports test accuracy, precision, recall, F1 score, and a confusion matrix.
Use `--data` to provide another CSV path or `--test-size` to change the test
fraction.

## Classification concepts

Classification predicts a discrete label from input features. The model learns
patterns from labeled training rows, then is evaluated on unseen test rows.
Accuracy is the fraction of correct predictions. Precision measures how many
predicted samples for a species are correct, recall measures how many actual
samples for that species were found, and F1 combines precision and recall.
