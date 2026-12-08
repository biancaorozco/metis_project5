# Handwritten Math Symbols to Text

A Random Forest model that reads an image of a handwritten equation and returns it as text. Built in a Jupyter notebook during the Metis Data Science Bootcamp (Project 5, fall 2019). I wrote about it on Medium: "Converting Handwritten Math Symbols into Text Using Random Forest."

## What it does

1. Trains a Random Forest classifier on labeled images of handwritten symbols: 43 classes covering digits, letters, and basic operators and brackets. Each 50 by 50 image is flattened into 2,500 features.
2. Uses 500 trees with a maximum depth of 9. Accuracy is about 75% on a held-out validation set, and about 80% on the training set as an overfitting check.
3. Reads whole equations with a sliding window that splits the image into one square slice per symbol, rescales each slice to 50 by 50, predicts each symbol, and joins the results into a string.
4. Tested on my own handwriting, such as `y=mx`, `3n-8`, and `25x+1`.

## Files

- `jupyter_code/math_model.ipynb`: the main notebook, with training, the sliding window, and equation tests. Start here.
- `jupyter_code/math_mvp.ipynb`: the first working version.
- `jupyter_code/math_unpickle.ipynb`: loads the pickled dataset and builds the training CSVs.
- `jupyter_code/one_hot.py` and `classes.txt`: label encoding and the list of 43 symbol classes.
- `images/`: sample equations and demo recordings.
- `presentation/`: the project slides.

## Running it

This repo is a record of my work, not a ready-to-run package.

- The training data is not included, and the notebooks point to folders on my computer.
- The code was written for Python 3.7 and an older pandas (below 2.0).

## Known limits

- It is a base model. Symbols need to be thick, and each image must be roughly square after slicing.
- The sliding window splits an image into equal-width slices, so it struggles with equations that are not laid out left to right with evenly sized symbols, such as the arithmetic mean formula, and some symbols are misread (for example `b` and `6`).
- The next step would be a convolutional neural network (CNN) trained on a wider range of handwriting styles.
