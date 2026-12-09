# ANN-Based Cancer Diagnosis — MD Anderson Cancer Institute

## Project Overview

This project develops an Artificial Neural Network (ANN) using TensorFlow/Keras to investigate how patient tumour measurements can support cancer diagnosis at MD Anderson Cancer Institute.

The task is framed as a **supervised binary-classification problem**. The model will learn patterns from the supplied labelled dataset and produce a predicted diagnosis class for each patient record.

> **Clinical-use disclaimer:** This is an academic machine-learning project, not a clinically validated diagnostic system. Its predictions must not be used to make patient-care decisions or replace assessment by qualified radiologists and clinicians.

## Objectives

- Explore and understand the supplied cancer-diagnosis dataset.
- Prepare numerical tumour measurements for ANN training.
- Build and train a feed-forward neural network with TensorFlow/Keras.
- Evaluate classification performance using clinically relevant metrics.
- Examine errors, especially false-negative predictions.
- Discuss limitations, fairness, governance and the need for clinical validation.

## Dataset

**File:** `BAN6440 M5 mdanderson_cancer_diagnosis.csv`

The supplied CSV contains **600 records and 14 columns**:

- `patient_id`: patient record identifier; exclude from model predictors.
- 12 numerical tumour-measurement features.
- `diagnosis`: binary target variable.

### Feature dictionary

| Column | Description |
|---|---|
| `mean_radius` | Mean radius measurement |
| `mean_texture` | Mean texture measurement |
| `mean_perimeter` | Mean perimeter measurement |
| `mean_area` | Mean area measurement |
| `mean_smoothness` | Mean smoothness measurement |
| `mean_compactness` | Mean compactness measurement |
| `mean_concavity` | Mean concavity measurement |
| `mean_concave_points` | Mean concave-points measurement |
| `mean_symmetry` | Mean symmetry measurement |
| `mean_fractal_dimension` | Mean fractal-dimension measurement |
| `worst_radius` | Worst radius measurement |
| `worst_area` | Worst area measurement |

The target column is `diagnosis`. The dataset contains two encoded classes (`0` and `1`), with 320 records labelled `0` and 280 labelled `1`. **The supplied file/context does not establish which numeric label represents malignant or benign disease. Confirm the label mapping from the dataset documentation or assignment materials before interpreting class-specific results.**

### Initial data checks

The supplied CSV was inspected and the following were observed:

- Shape: 600 rows × 14 columns.
- Missing values: none in the inspected columns.
- Duplicate rows: none detected.
- Target distribution: 320 class-0 records and 280 class-1 records.

These checks describe the supplied file; repeat them when the dataset is replaced or updated.

## Methodology

The intended workflow is:

1. **Data loading and inspection** — load the CSV and review its dimensions, data types, target distribution and data quality.
2. **Preprocessing** — separate `diagnosis` as the target, remove `patient_id` from the predictors, and use the 12 numerical measurements as input features.
3. **Data splitting** — create training and test sets, preferably using stratification to preserve the target-class proportions.
4. **Feature scaling** — fit a scaler on the training predictors only, then apply the fitted scaler to the test predictors to prevent data leakage.
5. **ANN construction** — implement a feed-forward neural network in TensorFlow/Keras. The final layer and loss function should be appropriate for binary classification.
6. **Training and validation** — train on the training set and use validation data or a validation split to monitor generalisation. Consider early stopping where appropriate.
7. **Evaluation** — assess the held-out test set using a confusion matrix, accuracy, precision, recall/sensitivity, specificity, F1-score and ROC-AUC where supported.
8. **Interpretation and governance** — review false negatives and false positives, document limitations and consider fairness, privacy and clinical oversight.

The final architecture, hyperparameters, random seed, split proportions and measured performance should be documented after the model has actually been implemented and run. They are intentionally not specified here as completed results.

## Evaluation Considerations

In a cancer-diagnosis setting, accuracy alone is insufficient. In particular:

- **Recall/sensitivity** measures the proportion of positive cases correctly identified.
- **Specificity** measures the proportion of negative cases correctly identified.
- **Precision** measures how many predicted-positive cases are actually positive.
- **F1-score** balances precision and recall.
- **ROC-AUC** measures ranking/discrimination across classification thresholds.
- **Confusion matrix** makes false-positive and false-negative counts visible.

The clinical meaning of “positive” depends on the confirmed `diagnosis` label mapping. Review false negatives carefully after that mapping is established. Metric priorities and decision thresholds require clinical input; they should not be selected solely to maximise a single score.

## Tools and Libraries

The project is intended to use:

- Python
- pandas and NumPy for data handling
- scikit-learn for data splitting, preprocessing and evaluation
- TensorFlow / Keras for the ANN
- Matplotlib / Seaborn for visualisations (if used)
- Jupyter Notebook for interactive development (if used)

Install the required packages in your Python environment as needed:

```bash
pip install pandas numpy scikit-learn tensorflow matplotlib seaborn jupyter
```

## Running the Project

1. Clone or download this project folder.
2. Place `BAN6440 M5 mdanderson_cancer_diagnosis.csv` in the project data folder or update the notebook/script path to its location.
3. Install the dependencies listed above.
4. Open the project notebook or run the Python training script (once created).
5. Execute the data exploration, preprocessing, training and evaluation steps in order.
6. Record the final model configuration, evaluation results and interpretation in the assignment report.

Example data-loading code:

```python
import pandas as pd

data = pd.read_csv("BAN6440 M5 mdanderson_cancer_diagnosis.csv")

X = data.drop(columns=["patient_id", "diagnosis"])
y = data["diagnosis"]

print("Dataset shape:", data.shape)
print("Feature shape:", X.shape)
print("Target distribution:")
print(y.value_counts().sort_index())
```

This example prepares the predictors and target; it does not train the ANN.

## Suggested Project Structure

```text
mdanderson-ann-cancer-diagnosis/
├── data/
│   └── BAN6440 M5 mdanderson_cancer_diagnosis.csv
├── notebooks/
│   └── ann_cancer_diagnosis.ipynb
├── src/
│   └── train_ann.py
├── outputs/
│   ├── figures/
│   └── metrics/
├── README.md
└── requirements.txt
```

This is a suggested organisation. Keep only files and folders that are actually part of the submitted project.

## Limitations, Ethics and Governance

- The dataset has 600 records; performance estimates may be uncertain and may not generalise to other hospitals or populations.
- The provenance, collection process, representativeness and clinical definitions of the supplied data should be verified before drawing clinical conclusions.
- The meaning of target labels `0` and `1` must be confirmed before interpreting diagnostic outcomes.
- Patient-level information should be handled securely and in accordance with applicable privacy and institutional requirements.
- Assess potential bias across relevant patient groups if the necessary demographic and clinical data are available and ethically approved for that analysis.
- Any real-world deployment would require independent external validation, clinical review, appropriate regulatory and institutional approvals, monitoring and human oversight.

## Project Status

**Current status:** Dataset identified and initial structural/data-quality checks completed. The README describes the proposed ANN workflow. Model implementation, training, evaluation metrics and clinical interpretation should be added only after those steps have been completed and verified.

## Academic Context

Prepared for the BAN6440 Module 5 assignment: *Implement an Artificial Neural Network (ANN) for Cancer Diagnosis using TensorFlow*, using the scenario of MD Anderson Cancer Institute.
