# Potato-Leaf-Disease-Classification
An image classification project that uses a convolutional neural network (CNN) to classify potato leaf images into disease and healthy categories.

## Project Overview

The notebook downloads the potato plant disease image dataset with KaggleHub, explores sample images, applies image preprocessing and augmentation, trains a CNN, and evaluates its predictions with a confusion matrix and classification report.

## Classes and Dataset

The saved notebook run reports three classes:

- `Potato___Early_blight`
- `Potato___Late_blight`
- `Potato___healthy`

The notebook uses the Kaggle dataset `hafiznouman786/potato-plant-diseases-data`. It reported 2,152 images in its training and validation split: 1,722 for training and 430 for validation.

The dataset is downloaded by the notebook with KaggleHub. Review the dataset's license and terms before redistributing its images or including them in a public GitHub repository.

## Model and Workflow

- Resize images to 224 × 224 pixels and use batches of 32
- Rescale pixel values and augment training images with rotations, shifts, shearing, zoom, and horizontal flips
- Reserve 20% of the data for validation
- Train a Sequential CNN with three convolution and max-pooling blocks, a dense layer, dropout, and a softmax output
- Train for 30 epochs using Adam and categorical cross-entropy
- Plot training and validation accuracy/loss; inspect predictions with a confusion matrix and classification report

## Recorded Evaluation

In the notebook's saved classification report, validation accuracy is approximately **47.4%** across 430 images. The healthy class has only 30 validation images, compared with 200 images for each blight class, and its recorded F1 score is 0.07. Treat these results as an educational experiment; the model needs further evaluation and improvement before practical use.

## Requirements

- Python 3.9 or later
- Jupyter Notebook or Google Colab
- TensorFlow
- KaggleHub
- NumPy
- Matplotlib
- Pillow
- scikit-learn
- seaborn

Install packages locally with:

```bash
pip install tensorflow kagglehub numpy matplotlib pillow scikit-learn seaborn jupyter
```

## Run the Notebook

1. Clone this repository and change into its folder:

   ```bash
   git clone [repository URL]
   cd [repository folder]
   ```

2. Open `MLTask4.ipynb` in Jupyter or upload it to Google Colab.
3. Run the cells from top to bottom. The first cell downloads the dataset through KaggleHub; internet access and any Kaggle authentication required by KaggleHub must be configured in your environment.

## Repository Contents

```text
.
└── MLTask4.ipynb
```

## Limitations

The validation generator is created from the same augmented `ImageDataGenerator` as the training generator, so validation images can also be randomly transformed. The notebook also shows class imbalance, particularly for the healthy category. Consider using a separate non-augmented validation pipeline, a stratified split, class weighting or balanced sampling, and additional evaluation before drawing conclusions about real-world performance.

## Author

Rahul P Trivedi
