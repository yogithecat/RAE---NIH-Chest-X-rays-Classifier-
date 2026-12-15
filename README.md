# RAE - NIH Chest X-Ray Classifier

## Project Overview

This project was developed for I 320D: Applied Machine Learning at the University of Texas at Austin.

The goal of this project is to develop a multi-label Convolutional Neural Network (CNN) capable of identifying selected pulmonary diseases from chest X-ray images. The model is intended to explore the potential of machine learning as a supplementary tool for medical image analysis.

## Demonstration

To see the project demonstration, open and run demo.ipynb in an editor of your choice. Alternatively, for better viewing you can render the .ipynb as a responsive webpage through the Voilà library. After Voilà is installed with ```pip install voila```, simply use the command ```voila [path to demo.ipynb]``` to render. In the demo users can run inference on 3 different prepared example x-rays or can choose to upload their own x-ray images for inference.

## Dataset

The project uses the [NIH Chest X-Ray Dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data), which contains 112,120 chest X-ray images from 30,805 patients.

The dataset was filtered to focus on the following labels:

- No Finding
- Infiltration
- Atelectasis
- Effusion
- Nodule

Approximately 87,000 images were retained after filtering.

### Data Preprocessing

- Checked for duplicate entries and missing values.
- Excluded images containing disease labels outside the selected classes.
- Resized grayscale images to 224 x 224 pixels.
- Normalized pixel values between 0 and 1.
- Encoded disease labels into multi-label binary vectors.
- Split the dataset into approximately 80% training, 10% validation, and 10% testing at the patient level to prevent data leakage.

## Model Architecture

The custom CNN consists of:

- Data augmentation through random rotation, zoom, and translation.
- Four convolutional blocks with 32, 64, 128, and 256 filters.
- Batch normalization, ReLU activation, and max pooling.
- Global average pooling.
- A dense layer of 256 neurons.
- A dropout rate of 40%.
- Four independent sigmoid output neurons.

No Finding is derived when none of the four disease scores meet their respective classification thresholds.

![Model Architecture](results_v2/model_architecture_summary.png)

### Training Configuration

| Parameter | Value |
|---|---|
| Maximum epochs | 30 |
| Batch size | 32 |
| Initial learning rate | 0.001 |
| Optimizer | Adam |
| Loss function | Weighted Binary Cross-Entropy |
| Total parameters | 456,100 |
| Early stopping metric | Validation PR AUC |

Weighted binary cross-entropy was used to address class imbalance. Positive class weights were calculated using the training dataset. Individual classification thresholds were optimized by maximizing the F1 score of each disease on the validation dataset.

## Results

The trained CNN was compared against a baseline that always predicts No Finding.

| Evaluation Metric | Baseline | Custom CNN |
|---|---:|---:|
| Exact Match Accuracy | 0.6963 | 0.4898 |
| Hamming Loss | 0.1383 | 0.2348 |
| Macro F1 | 0.1642 | 0.3977 |
| Micro F1 | 0.6682 | 0.5270 |
| Macro Precision | 0.1393 | 0.3533 |
| Macro Recall | 0.2000 | 0.5249 |
| Macro ROC AUC | 0.5000 | 0.7293 |
| Macro Average Precision | 0.2169 | 0.3707 |

The trained CNN achieved an approximately 142% relative improvement in macro F1 compared to the baseline. Although the baseline achieved higher exact match accuracy due to class imbalance, it was unable to identify any of the four diseases.

Test evaluation metrics include all five labels, while training and validation AUC metrics are calculated across the four disease labels, excluding No Finding.

### Training Performance

![Training ROC AUC](results_v2/training_roc_auc.png)

![Training PR AUC](results_v2/training_pr_auc.png)

The training and validation AUC curves generally improve throughout training and remain relatively close during later epochs. This suggests that there is no strong evidence of sustained overfitting. However, the relatively low PR AUC indicates that the model still struggles to balance precision and recall when detecting diseases.

### Classification Thresholds

| Disease | Threshold |
|---|---:|
| Infiltration | 0.5393 |
| Atelectasis | 0.5264 |
| Effusion | 0.6358 |
| Nodule | 0.6324 |

No Finding does not have an independent classification threshold. It is predicted only when all four disease labels are inactive.

## Repository Structure

| File or Directory | Description |
|---|---|
| `main.py` | Main training and evaluation pipeline |
| `model.py` | CNN architecture, loss function, training, and evaluation |
| `utilities.py` | Data preprocessing, dataset creation, and visualization |
| `constants.py` | Project paths and model configuration |
| `best_model_v2.keras` | Saved trained CNN |
| `results_v2/` | Evaluation metrics, classification thresholds, and visualizations |
| `data/` | Local dataset directory (not included in the repository) |
| `README.md` | Project documentation and usage instructions |
| `requirements.txt` | Required Python libraries and versions |

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/yogithecat/RAE---NIH-Chest-X-rays-Classifier-.git
cd RAE---NIH-Chest-X-rays-Classifier-
```

Ensure that you are on the branch containing the V2 model and results.

### 2. Install dependencies

Python 3.12 was used during development. Creating a virtual environment is recommended.

```bash
python -m venv .venv
```

Activate the virtual environment on Linux, macOS, or WSL:

```bash
source .venv/bin/activate
```

Alternatively, activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

For NVIDIA GPU acceleration on Linux or WSL, install TensorFlow with CUDA support:

```bash
pip install "tensorflow[and-cuda]==2.21.0"
```

The required package versions match the development environment. Installation on a fresh environment has not been independently tested.

### 3. Download the dataset

Download the [NIH Chest X-Ray Dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data) from Kaggle and organize the files according to the paths defined in `constants.py`.

The dataset should follow this directory structure:

```text
data/
├── Data_Entry_2017.csv
└── images/
    ├── images_001/
    │   └── images/
    ├── images_002/
    │   └── images/
    ├── ...
    └── images_012/
        └── images/
```

The dataset is not included in the repository due to its size.

### 4. Train and evaluate the model

```bash
python main.py
```

This will:

- Load and preprocess the dataset.
- Generate class distribution visualizations.
- Split the dataset into training, validation, and testing sets.
- Calculate positive class weights.
- Train the CNN.
- Optimize classification thresholds.
- Evaluate the trained model against the baseline.
- Save evaluation metrics and training visualizations.

GPU acceleration is recommended for training due to the size of the dataset.

Running `main.py` retrains the model and may overwrite existing V2 results.

The trained model is also included in the repository, so retraining is not necessary for inference.

## Limitations and Future Work

- Significant class imbalance remains a challenge for disease detection.
- The model is limited to four selected diseases.
- No Finding does not necessarily indicate that a patient is healthy.
- Sigmoid output scores should not be interpreted as calibrated probabilities.
- The model has not been clinically validated and should not be used for medical diagnosis.

Future improvements could include transfer learning with pretrained architectures such as ResNet50, higher-resolution images, improved class imbalance handling, and further hyperparameter optimization.

## Contributors

- Alexander Carrara
- Ethan Eckmann
- Rian Kahlon

## References

- [NIH Chest X-Ray Dataset](https://www.kaggle.com/datasets/nih-chest-xrays/data)
- [Multi-Label Classification of Chest X-ray Abnormalities Using Transfer Learning Techniques](https://doi.org/10.3390/jpm13101426)
