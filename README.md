# Water Quality Prediction and Analysis

Machine Learning major project completed as part of the **VOIS (Vodafone Intelligent Solutions) x AICTE x Edunet Foundation** Data Science internship.

This project builds a binary classification pipeline that predicts whether a water sample is **Potable (1)** or **Non-Potable (0)** from nine physical and chemical water-quality measurements.

> **Disclaimer:** This model is a data-driven analytical screening tool based on historical patterns in `water_potability.csv`. It is **not** a substitute for official laboratory water-safety testing or certification.

## Objective

- Analyze the Water Potability dataset through exploratory data analysis (EDA)
- Build a leakage-free preprocessing pipeline for missing values and scaling
- Train and compare multiple classification models
- Select the best model by F1-Score (robust to class imbalance), persist it, and generate evaluation artifacts

## Dataset

`dataset/water_potability.csv` contains 9 input features plus the target label:

| Feature | Description |
|---|---|
| `ph` | pH value of water |
| `Hardness` | Calcium and magnesium content |
| `Solids` | Total dissolved solids (ppm) |
| `Chloramines` | Chloramine concentration (ppm) |
| `Sulfate` | Sulfate concentration (mg/L) |
| `Conductivity` | Electrical conductivity (microS/cm) |
| `Organic_carbon` | Organic carbon content (ppm) |
| `Trihalomethanes` | Trihalomethane concentration (microg/L) |
| `Turbidity` | Measure of light-emission by suspended matter (NTU) |
| `Potability` | Target: `1` = Potable, `0` = Non-Potable |

Notes:
- Missing values exist in `ph` (491), `Sulfate` (781), and `Trihalomethanes` (162).
- The target is imbalanced (~61% Non-Potable, ~39% Potable).

## Approach

1. **Data inspection and cleaning** - missing-value audit, duplicate removal.
2. **EDA** - class distribution, correlation heatmap, boxplots by potability, missing-value visualizations.
3. **Preprocessing pipeline** - `SimpleImputer(strategy="median")` and `StandardScaler` fitted only on the training data inside a `scikit-learn` `Pipeline` to prevent data leakage; stratified 80/20 train-test split.
4. **Model training and comparison** - Logistic Regression, Decision Tree, and Random Forest.
5. **Evaluation** - accuracy, precision, recall, F1-Score, confusion matrices, feature importance.
6. **Persistence** - the best model (by F1-Score) is saved with `joblib` and reload-verified.

## Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Decision Tree | 0.5960 | 0.4813 | 0.4531 | **0.4668** |
| Random Forest | 0.6677 | 0.6484 | 0.3242 | 0.4323 |
| Logistic Regression | 0.6098 | 0.0000 | 0.0000 | 0.0000 |

The **Decision Tree** pipeline achieved the best F1-Score and is saved at `models/best_water_quality_model.joblib`. Tree-based models capture non-linear feature interactions better than Logistic Regression on this dataset, where linear correlations with `Potability` are very weak.

## Repository Structure

```
.
|-- dataset/
|   `-- water_potability.csv
|-- notebook/
|   `-- Water_Quality_Prediction.ipynb
|-- models/
|   `-- best_water_quality_model.joblib
|-- outputs/
|   |-- model_comparison.csv
|   |-- potability_distribution.png
|   |-- correlation_heatmap.png
|   |-- missing_values.png
|   |-- feature_boxplots_by_potability.png
|   |-- confusion_matrices_all.png
|   |-- confusion_matrix_best.png
|   |-- feature_importance_decision_tree.png
|   `-- feature_importance_random_forest.png
|-- docs/
|   |-- Major_Project_WaterQualityPrediction.docx
|   |-- Vois_major_Project_Shivam_Maurya.pptx
|   |-- VOIS_MACHINE_LEARNING_CERTIFICATE.pdf
|   `-- VOIS_MACHINE_LEARNING_CERTIFICATE_PHOTO.jpg
|-- requirements.txt
|-- LICENSE
`-- README.md
```

## Getting Started

```bash
pip install -r requirements.txt
```

Open the notebook and run all cells:

```bash
jupyter notebook notebook/Water_Quality_Prediction.ipynb
```

The notebook reads the dataset from `../dataset/` and writes plots and the trained model to `../outputs/` and `../models/` respectively.

### Quick Inference

```python
import joblib
import pandas as pd

model = joblib.load("models/best_water_quality_model.joblib")

sample = pd.DataFrame([{
    "ph": 7.2,
    "Hardness": 180.0,
    "Solids": 15000.0,
    "Chloramines": 7.0,
    "Sulfate": 300.0,
    "Conductivity": 400.0,
    "Organic_carbon": 12.0,
    "Trihalomethanes": 60.0,
    "Turbidity": 3.5,
}])

print("Potable" if model.predict(sample)[0] == 1 else "Non-Potable")
```

## Key Observations and Limitations

- **No data leakage:** imputation medians are learned strictly from `X_train` inside the pipeline.
- **Class imbalance:** accuracy alone is misleading; precision, recall, and false positives must be examined together.
- **Weak signal:** only nine physical/chemical features are available, with no microbiological indicators (e.g., bacteria or pathogens).
- **Not for certification:** predictions support preliminary screening only and cannot replace official laboratory water-safety testing.

## Author

**Shivam Maurya** - VOIS x AICTE x Edunet Foundation Data Science Internship

## License

This project is licensed under the [MIT License](LICENSE).
