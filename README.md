# Student Performance Prediction

Predicting a student's exam score from 7 daily habits, then converting it to a grade (A / B / C / D).
Includes a custom **censored (Tobit) regression** for scores capped at 100, a comparison of 7 algorithms, K-Means student segments, and a **Streamlit app**.

![Streamlit app – prediction page](images/app_predict.png)

## Results at a glance

| Metric (200 unseen test students) | Value |
|---|---|
| R² | **0.911** |
| Mean absolute error | **4.07 points** |
| Grade accuracy | **77.5%** (estimated ceiling for these features: ~78%) |
| Wrong grades more than one grade off | **0** |

## Problem

The exam score runs from 0 to 100 and the grade is a fixed cut of it (A ≥ 90, B ≥ 80, C ≥ 70, D < 70).
The model predicts the **score** rather than the grade, because the score carries more information: 81 and 89 are both a B, but they are not the same student.

## Data

- [Student Habits vs Academic Performance](https://www.kaggle.com/datasets/jayaantanaath/student-habits-vs-academic-performance) (Kaggle): 1,000 simulated students, 15 features and an exam score.
- `prepare_data.py` adds the `Grade` column and saves `data.csv`. The prepared file is already included.

## Approach

1. **Data cleaning.** Checked for duplicates (including the same student under a new ID), impossible values (for example a day longer than 24 h), grade/score consistency, and IQR outliers. The only fix needed was 91 missing `parental_education_level` values, which were filled with `Unknown` after confirming they were unrelated to the score.
2. **EDA.** Study hours are the strongest driver (r = 0.83), followed by mental health (r = 0.32). Age and all categorical columns barely move the score, so the model keeps **7 numeric habits**.
3. **The 100-point cap.** 48 students scored exactly 100, so their true level is "100 or more". Plain linear regression treats those scores as exact and flattens the line at the top. I implemented a **Capped Linear Regression (Tobit model)** as a scikit-learn estimator using maximum likelihood (`scipy.optimize`). It is still one weight per habit, so it is as easy to explain as linear regression.
4. **Model selection.** 80/20 split stratified by grade, then 5-fold stratified cross-validation on the training set only, scored on **grade accuracy** (the real goal) and MAE.
5. **Comparison.** Linear Regression, Capped Linear Regression, Decision Tree (tuned with GridSearchCV), Neural Network (MLP 64-32), Naive Bayes, plus Random Forest and Gradient Boosting in cross-validation.
6. **Segmentation.** K-Means (k = 4) groups students by habits alone.

## Results

| Model | R² | MAE | Grade accuracy | Macro F1 |
|---|---|---|---|---|
| **Capped Linear Regression** | **0.911** | **4.07** | **77.5%** | **0.713** |
| Linear Regression | 0.911 | 4.13 | 76.0% | 0.702 |
| Neural Network (MLP) | 0.887 | 4.51 | 75.5% | 0.697 |
| Naive Bayes (predicts grade directly) | – | – | 67.5% | 0.566 |
| Decision Tree | 0.753 | 6.85 | 67.0% | 0.605 |

![Confusion matrices for all models](images/confusion_matrices_all_models.png)

**Why the linear model wins:** the habits relate to the score in straight lines, so trees only add steps and noise, and the network can't beat a line. The one real problem in the data was the cap at 100, and the Tobit model handles exactly that.

## What limits accuracy

- All 45 wrong grades belong to students whose real score is **within 5 points of a cut-off**. None is off by two grades.
- About ±5.2 points of each score can't be explained by the habits. A simulation with that much noise shows that **~78% grade accuracy is the ceiling** for any model using these features, and this model reaches it.
- B and C are only 10 points wide, so they are the hardest grades. Moving the cut-offs was tested and made overall accuracy slightly worse, so the real 90 / 80 / 70 cut-offs are kept.
- Going higher would need **new information** (for example past grades), not a more complex model.

| Actual vs predicted | Effect of each habit |
|---|---|
| ![Actual vs predicted](images/actual_vs_predicted.png) | ![Feature effects](images/feature_effects.png) |

## K-Means segments

| Group | Typical habits | Average score |
|---|---|---|
| Balanced | Good sleep, regular exercise, little Netflix | 77 |
| Calm but inactive | Best mental health, little exercise | 73 |
| Stressed & inactive | Low mental health, little exercise | 65 |
| Tired & screen-heavy | Least sleep, most Netflix, low mental health | 63 |

Study hours are about the same in every group, so the groups differ in lifestyle, not effort. The groups overlap a lot, which is why scores are predicted with regression rather than clusters.

## Streamlit app

Four pages: predict a student (with how each habit moves the prediction), compare algorithms, K-Means groups, and the data.

![Algorithm comparison page](images/app_compare.png)

## Run it

```bash
git clone https://github.com/karimwalid0/student-performance-prediction.git
cd student-performance-prediction
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

streamlit run app.py            # the app
jupyter notebook student_performance_prediction.ipynb   # the analysis (needs Jupyter installed)
```

The notebook's charts are interactive Plotly charts. GitHub doesn't display them, so run the notebook locally to see them.

## Project structure

```
├── student_performance_prediction.ipynb   # full analysis: cleaning, EDA, modeling, evaluation
├── app.py                                 # Streamlit interface
├── data.csv                               # prepared dataset (Kaggle + Grade column)
├── prepare_data.py                        # how data.csv was built
├── images/                                # charts and app screenshots used in this README
└── requirements.txt
```

## Tools

Python · pandas · NumPy · SciPy · scikit-learn · Plotly · Matplotlib · Streamlit

---
Individual university course project, Faculty of Computer Science, Sadat Academy for Management Sciences (supervised by Dr. Wael). Author: **Karim Walid** · [LinkedIn](https://www.linkedin.com/in/karim-walid-3129b8282)
