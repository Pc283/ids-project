# Network Intrusion Detection System — UNSW-NB15

**Live Demo:** https://ids-project-p.streamlit.app/  
**GitHub:** https://github.com/Pc283/ids-project

A machine-learning-based Network Intrusion Detection System using the UNSW-NB15 benchmark dataset. The project explores binary and multiclass attack classification, compares machine learning models, and deploys a binary XGBoost classifier through an interactive Streamlit application.

## Dataset

- Dataset: UNSW-NB15
- Training samples: 175,341
- Testing samples: 82,332
- Features: 34 input features
- Binary target: `label`
- Multiclass target: `attack_cat`

The project uses the provided training and testing split. Dataset files are not included in this repository.

## Methodology

1. **Preprocessing**
   - Removed `label` and `attack_cat` from binary model input features to prevent target leakage.
   - Applied one-hot encoding to categorical features: `proto`, `service`, and `state`.
   - Applied standard scaling to numerical features.
   - Used an sklearn pipeline to fit preprocessing on training data.

2. **Binary classification**
   - Logistic Regression
   - Random Forest
   - XGBoost

3. **Threshold tuning**
   - Selected the decision threshold using a validation split from the training data.
   - Kept the test set separate for final evaluation.

4. **Multiclass experiments**
   - Evaluated attack-category classification.
   - Compared unweighted and class-weighted XGBoost models.

## Binary Classification Results

Results on the test set using the default 0.5 threshold:

| Model | ROC-AUC | False Positive Rate | Attack Recall |
|---|---:|---:|---:|
| Logistic Regression | 0.911 | 41.34% | 96.8% |
| Random Forest | 0.976 | 26.80% | 97.4% |
| XGBoost | 0.981 | 25.49% | 97.5% |

### XGBoost with tuned threshold

The threshold selected on the validation set was approximately **0.668**.

| Metric | Result |
|---|---:|
| Accuracy | 90.7% |
| Attack Recall | 94.2% |
| False Positive Rate | 13.52% |

Threshold tuning reduced false positives while retaining strong attack detection.

## Feature Importance

The XGBoost model assigned approximately 42.6% of its feature importance to `swin` (TCP window size), followed by `dload`.

This indicates that the model relies heavily on certain network-flow features. Such reliance may affect generalization to traffic from different network environments.

![Feature Importance](feature_importance.png)

## Multiclass Classification Findings

Class weighting increased macro recall from approximately 0.51 to 0.63 and improved recall for some minority classes.

However, this came with trade-offs:
- Overall accuracy decreased.
- Precision for some rare attack classes was low.
- Normal-class recall decreased from approximately 0.80 to 0.61.
- Macro-F1 remained nearly unchanged (0.49 versus 0.50).

This demonstrates the difficulty of handling imbalanced attack categories.

![Multiclass Confusion Matrix](confusion_multiclass.png)

## Limitations

- Evaluation is based on the UNSW-NB15 benchmark, not live network traffic.
- The tuned model still has a false positive rate of approximately 13.5%.
- Some attack categories have very few test examples, making their metrics less reliable.
- Performance on real-world networks has not been established.

## Run Locally

Clone the repository:

```bash
git clone https://github.com/Pc283/ids-project.git
cd ids-project
```

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

## Project Structure

```text
ids-project/
├── app.py
├── requirements.txt
├── sample_flows.csv
├── models/
│   └── ids_model.joblib
├── src/
│   └── preprocess.py
├── 01_eda.ipynb
├── 02_models.ipynb
├── feature_importance.png
└── confusion_multiclass.png
```

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib and Seaborn
- Streamlit
- Joblib

## Author

Pranjal Choudhary