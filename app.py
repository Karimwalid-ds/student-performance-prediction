"""
Student Performance Prediction - Streamlit interface
Group DS2 - Supervised by Dr. Wael

Run:  streamlit run app.py      (data.csv must be in the same folder)
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

# --------------------------------------------------------------------------------------
# Page setup and style
# --------------------------------------------------------------------------------------
st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓", layout="wide")

NAVY, BLUE, LIGHT_BLUE, ORANGE, MUTED = "#14213D", "#1C5CAB", "#9EC5F4", "#C2511F", "#5F5E5A"
GRADE_COLORS = {"A": "#104281", "B": "#256ABF", "C": "#5598E7", "D": "#86B6EF"}
FINAL = "Capped Linear Regression"

st.markdown(f"""
<style>
.block-container {{ padding-top: 1.6rem; max-width: 1250px; }}
.hero {{ background: {NAVY}; color: #F4F3EF; padding: 26px 32px; border-radius: 16px; margin-bottom: 22px; }}
.hero h1 {{ color: #F4F3EF; font-size: 2.0rem; margin: 0 0 4px 0; }}
.hero p {{ color: #C9D6EA; margin: 0; font-size: 1.02rem; }}
.card {{ background: #FFFFFF; border: 1px solid #E4E2DA; border-radius: 14px; padding: 18px 22px; min-height: 165px; }}
.card-label {{ color: {MUTED}; font-size: 0.82rem; text-transform: uppercase; letter-spacing: .08em; font-weight: 600; }}
.card-value {{ color: {NAVY}; font-size: 2.3rem; font-weight: 700; line-height: 1.15; }}
.card-sub {{ color: {MUTED}; font-size: 0.92rem; }}
.badge {{ display: inline-block; padding: 4px 18px; border-radius: 999px; font-weight: 700; font-size: 2.0rem; }}
.section-note {{ color: {MUTED}; font-size: 0.95rem; }}
.footer {{ color: {MUTED}; font-size: 0.85rem; text-align: center; margin-top: 40px; }}
</style>
""", unsafe_allow_html=True)


def card(label, value, sub="", value_html=None, small=False):
    size = ' style="font-size:1.25rem;line-height:1.3;padding:6px 0"' if small else ""
    st.markdown(f'<div class="card"><div class="card-label">{label}</div>'
                f'<div class="card-value"{size}>{value_html or value}</div><div class="card-sub">{sub}</div></div>',
                unsafe_allow_html=True)


def grade_badge(g):
    text = "#14213D" if g == "D" else "#FFFFFF"
    return f'<span class="badge" style="background:{GRADE_COLORS[g]};color:{text}">{g}</span>'


# --------------------------------------------------------------------------------------
# Model code (same as the notebook)
# --------------------------------------------------------------------------------------
class CappedLinearRegression(BaseEstimator, RegressorMixin):
    """Linear regression that knows scores stop at `cap` (Tobit model)."""

    def __init__(self, cap=100):
        self.cap = cap

    def fit(self, X, y):
        X = np.c_[np.ones(len(X)), X]
        y = np.asarray(y)
        capped = y >= self.cap

        def loss(params):
            w, sigma = params[:-1], np.exp(params[-1])
            pred = X @ w
            return -(norm.logpdf(y[~capped], pred[~capped], sigma).sum()
                     + norm.logsf(self.cap, pred[capped], sigma).sum())

        start = np.r_[np.linalg.lstsq(X, y, rcond=None)[0], np.log(y.std())]
        params = minimize(loss, start, method="L-BFGS-B").x
        self.intercept_, self.coef_, self.sigma_ = params[0], params[1:-1], np.exp(params[-1])
        return self

    def predict(self, X):
        return np.asarray(X) @ self.coef_ + self.intercept_


def to_grade(score):
    score = np.asarray(score)
    return np.select([score >= 90, score >= 80, score >= 70], ["A", "B", "C"], default="D")


FEATURES = ["study_hours_per_day", "mental_health_rating", "exercise_frequency", "sleep_hours",
            "attendance_percentage", "social_media_hours", "netflix_hours"]
NICE = {"study_hours_per_day": "Study hours", "mental_health_rating": "Mental health",
        "exercise_frequency": "Exercise", "sleep_hours": "Sleep hours", "attendance_percentage": "Attendance",
        "social_media_hours": "Social media", "netflix_hours": "Netflix"}
GROUP_INFO = {
    "Balanced": "Good sleep, regular exercise, little Netflix",
    "Calm but inactive": "Best mental health, little exercise",
    "Stressed & inactive": "Low mental health, little exercise",
    "Tired & screen-heavy": "Least sleep, most Netflix, low mental health",
}


@st.cache_data
def load_data():
    df = pd.read_csv("data.csv")
    df["parental_education_level"] = df["parental_education_level"].fillna("Unknown")
    return df.drop(columns="student_id")


@st.cache_resource(show_spinner="Training all the models (first run only)...")
def train_everything(df):
    X, y = df[FEATURES], df["exam_score"]
    X_tr, X_te, y_tr, y_te, g_tr, g_te = train_test_split(
        X, y, df["Grade"], test_size=0.2, random_state=42, stratify=df["Grade"])

    tree = GridSearchCV(DecisionTreeRegressor(random_state=42),
                        {"max_depth": [3, 4, 5, 6, 8, 10], "min_samples_leaf": [1, 5, 10, 20]},
                        cv=5, scoring="neg_mean_absolute_error").fit(X_tr, y_tr).best_estimator_
    regressors = {
        FINAL: make_pipeline(StandardScaler(), CappedLinearRegression()),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Decision Tree": tree,
        "Neural Network": make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 32), alpha=1.0, early_stopping=True, max_iter=3000, random_state=42)),
    }
    classifiers = {"Naive Bayes": make_pipeline(StandardScaler(), GaussianNB())}

    metrics, grade_preds = {}, {}

    def score_grades(name, pred_grade, pred_score=None):
        row = {"Type": "Regression → grade" if pred_score is not None else "Classification"}
        if pred_score is not None:
            row["R²"] = r2_score(y_te, pred_score)
            row["MAE"] = mean_absolute_error(y_te, pred_score)
            row["RMSE"] = mean_squared_error(y_te, pred_score) ** 0.5
        row["Accuracy"] = accuracy_score(g_te, pred_grade)
        row["Precision"] = precision_score(g_te, pred_grade, average="macro", zero_division=0)
        row["Recall"] = recall_score(g_te, pred_grade, average="macro", zero_division=0)
        row["F1"] = f1_score(g_te, pred_grade, average="macro")
        metrics[name], grade_preds[name] = row, pred_grade

    for name, m in regressors.items():
        s = np.clip(m.fit(X_tr, y_tr).predict(X_te), 0, 100)
        score_grades(name, to_grade(s), s)
    for name, m in classifiers.items():
        score_grades(name, m.fit(X_tr, g_tr).predict(X_te))

    # final model: retrained on all students for the predictions page
    final = make_pipeline(StandardScaler(), CappedLinearRegression()).fit(X, y)
    for name, m in list(regressors.items()) + list(classifiers.items()):
        m.fit(X, df["Grade"] if name in classifiers else y)

    # K-Means groups (same settings as the notebook)
    km_scaler = StandardScaler().fit(X)
    kmeans = KMeans(n_clusters=4, n_init=10, random_state=42).fit(km_scaler.transform(X))
    labels = kmeans.labels_
    avg = pd.Series(df["exam_score"].values).groupby(labels).mean().sort_values(ascending=False)
    names = dict(zip(avg.index, ["Balanced", "Calm but inactive", "Stressed & inactive", "Tired & screen-heavy"]))

    met = pd.DataFrame(metrics).T
    num = [c for c in met.columns if c != "Type"]
    met[num] = met[num].astype(float)
    return dict(final=final, regressors=regressors, classifiers=classifiers, metrics=met,
                grade_preds=grade_preds, grade_test=g_te, km_scaler=km_scaler, kmeans=kmeans,
                group=pd.Series(labels).map(names).values, group_names=names, means=X.mean())


df = load_data()
M = train_everything(df)

# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🎓 Student Performance")
    page = st.radio("Go to", ["Predict a student", "Compare algorithms", "Student groups (K-Means)", "About the data"],
                    label_visibility="collapsed")
    st.divider()
    st.markdown(f"**Final model:** {FINAL}")
    st.caption("Grades: A ≥ 90 · B ≥ 80 · C ≥ 70 · D below 70")
    st.divider()
    st.caption("Group DS2 · Supervised by Dr. Wael")

# ======================================================================================
# Page 1: Predict
# ======================================================================================
if page == "Predict a student":
    st.markdown('<div class="hero"><h1>Predict a student’s exam score</h1>'
                '<p>Enter the student’s daily habits. The model predicts the score, then turns it into a grade.</p></div>',
                unsafe_allow_html=True)

    left, right = st.columns([1, 1.35], gap="large")
    with left:
        st.subheader("Daily habits")
        st.markdown("**Study & school**")
        study = st.slider("Study hours per day", 0.0, 9.0, 3.5, 0.1)
        attendance = st.slider("Attendance (%)", 50.0, 100.0, 85.0, 0.5)
        st.markdown("**Lifestyle**")
        sleep = st.slider("Sleep hours per night", 3.0, 10.0, 6.5, 0.1)
        exercise = st.slider("Exercise (days per week)", 0, 7, 3)
        social = st.slider("Social media hours per day", 0.0, 8.0, 2.5, 0.1)
        netflix = st.slider("Netflix hours per day", 0.0, 6.0, 1.8, 0.1)
        st.markdown("**Wellbeing**")
        mental = st.slider("Mental health rating (1 = poor, 10 = excellent)", 1, 10, 5)

    student = pd.DataFrame([{"study_hours_per_day": study, "mental_health_rating": mental,
                             "exercise_frequency": exercise, "sleep_hours": sleep,
                             "attendance_percentage": attendance, "social_media_hours": social,
                             "netflix_hours": netflix}])[FEATURES]
    score = float(np.clip(M["final"].predict(student)[0], 0, 100))
    grade = to_grade(score).item()
    group = M["group_names"][int(M["kmeans"].predict(M["km_scaler"].transform(student))[0])]

    with right:
        st.subheader("Prediction")
        c1, c2, c3 = st.columns(3)
        with c1:
            card("Predicted score", f"{score:.1f}", "out of 100, usually within ±4 points")
        with c2:
            card("Grade", "", "from the 90 / 80 / 70 cut-offs", value_html=grade_badge(grade))
        with c3:
            card("K-Means group", group, GROUP_INFO[group], small=True)

        nxt = {"D": ("C", 70), "C": ("B", 80), "B": ("A", 90)}.get(grade)
        st.write("")
        if nxt:
            st.progress(min(score / nxt[1], 1.0),
                        text=f"{nxt[1] - score:.1f} more points needed to reach grade {nxt[0]}")
        else:
            st.progress(1.0, text="Top grade reached")

        # how each habit pushes this student's score away from the average student
        pipe = M["final"]
        effect = pipe[-1].coef_ / pipe[0].scale_ * (student.iloc[0] - pipe[0].mean_)
        effect = pd.Series(effect.values, index=[NICE[f] for f in FEATURES]).sort_values()
        fig = go.Figure(go.Bar(x=effect.values, y=effect.index, orientation="h",
                               marker_color=[BLUE if v >= 0 else ORANGE for v in effect.values],
                               text=[f"{v:+.1f}" for v in effect.values], textposition="outside"))
        lim = max(5.0, float(effect.abs().max()) * 1.35)
        fig.update_layout(title="What moves this prediction (points vs. an average student)",
                          height=360, margin=dict(l=10, r=30, t=50, b=10), xaxis_title="Points",
                          xaxis_range=[-lim, lim],
                          plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)")
        fig.add_vline(x=0, line_color="#C3C2B7")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("How do the other algorithms see this student?"):
            rows = []
            for name, m in M["regressors"].items():
                s = float(np.clip(m.predict(student)[0], 0, 100))
                rows.append({"Algorithm": name, "Predicted score": round(s, 1), "Grade": to_grade(s).item()})
            for name, m in M["classifiers"].items():
                rows.append({"Algorithm": name, "Predicted score": None, "Grade": m.predict(student)[0]})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            st.caption("Naive Bayes predicts the grade directly, so it gives no score.")

# ======================================================================================
# Page 2: Compare algorithms
# ======================================================================================
elif page == "Compare algorithms":
    st.markdown('<div class="hero"><h1>Comparing the algorithms</h1>'
                '<p>Every model was trained on the same 800 students and tested on the same 200 unseen students.</p></div>',
                unsafe_allow_html=True)
    met = M["metrics"].sort_values("Accuracy", ascending=False)
    fin = met.loc[FINAL]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Chosen model", "Capped Linear<br>Regression", "best overall on the test set", small=True)
    with c2:
        card("Grade accuracy", f"{fin['Accuracy']:.1%}", "students with the right grade")
    with c3:
        card("Average error", f"{fin['MAE']:.2f}", "points (MAE)")
    with c4:
        card("R²", f"{fin['R²']:.3f}", "of the score differences explained")

    st.write("")
    st.subheader("All metrics")
    fmt = {"R²": "{:.3f}", "MAE": "{:.2f}", "RMSE": "{:.2f}", "Accuracy": "{:.1%}",
           "Precision": "{:.3f}", "Recall": "{:.3f}", "F1": "{:.3f}"}
    show = met.copy()
    for col, f in fmt.items():
        show[col] = [("—" if pd.isna(v) else f.format(v)) for v in met[col]]
    st.dataframe(
        show.style.apply(lambda r: ["background-color:#DCE8F8;font-weight:600" if r.name == FINAL else "" for _ in r], axis=1),
        use_container_width=True)
    with st.expander("What do these metrics mean?"):
        st.markdown("""
| Metric | Measures | Good value |
|---|---|---|
| **R²** | Share of the differences in scores the model explains | close to 1 |
| **MAE** | Average error in points | small |
| **RMSE** | Like MAE, but big mistakes count more | small |
| **Accuracy** | Share of students who get the right grade | high |
| **Precision** | When the model says "B", how often is it really B | high |
| **Recall** | Of the real B students, how many the model found | high |
| **F1** | Precision and recall combined (averaged over A/B/C/D) | high |

R², MAE and RMSE only exist for models that predict a **score**. Naive Bayes predicts the grade directly.
""")

    col_a, col_b = st.columns(2)
    colors = [BLUE if n == FINAL else LIGHT_BLUE for n in met.index]
    with col_a:
        fig = go.Figure(go.Bar(x=met.index, y=met["Accuracy"], marker_color=colors,
                               text=met["Accuracy"].map("{:.1%}".format), textposition="outside"))
        fig.update_layout(title="Grade accuracy (higher is better)", yaxis_tickformat=".0%", yaxis_range=[0, 1],
                          height=400, plot_bgcolor="white", margin=dict(t=50, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        mae = met["MAE"].dropna().sort_values()
        fig = go.Figure(go.Bar(x=mae.index, y=mae, marker_color=[BLUE if n == FINAL else LIGHT_BLUE for n in mae.index],
                               text=mae.map("{:.2f}".format), textposition="outside"))
        fig.update_layout(title="Average error in points, MAE (lower is better)", height=400,
                          plot_bgcolor="white", margin=dict(t=50, b=10), yaxis_range=[0, mae.max() * 1.2])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Where does each model go wrong?")
    col_c, col_d = st.columns([1, 1.2])
    with col_c:
        chosen = st.selectbox("Confusion matrix for", list(met.index))
        cm = confusion_matrix(M["grade_test"], M["grade_preds"][chosen], labels=list("ABCD"))
        fig = px.imshow(cm, x=list("ABCD"), y=list("ABCD"), text_auto=True, color_continuous_scale="Blues",
                        labels=dict(x="Predicted grade", y="Real grade", color="Students"))
        fig.update_layout(height=420, coloraxis_showscale=False, margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Rows are the real grades, columns the predicted ones. The diagonal is correct.")
    with col_d:
        rec = pd.DataFrame({n: recall_score(M["grade_test"], M["grade_preds"][n], labels=list("ABCD"), average=None)
                            for n in met.index}, index=list("ABCD")).T
        long = rec.reset_index().melt(id_vars="index", var_name="Grade", value_name="Recall")
        fig = px.bar(long, x="Grade", y="Recall", color="index", barmode="group",
                     color_discrete_sequence=[BLUE, "#EB6834", "#1BAF7A", "#EDA100", "#6250D6"],
                     labels={"index": "Model"}, title="Recall for each grade")
        fig.update_layout(height=470, yaxis_tickformat=".0%", plot_bgcolor="white", margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Why we keep Capped Linear Regression")
    st.markdown("""
- **Best or tied-best on almost every metric:** the lowest MAE and RMSE, and the highest grade accuracy, recall and F1.
  Plain Linear Regression ties on R² and has slightly higher precision.
- **It understands the 100-point cap:** 48 students scored exactly 100, and this model treats that as "100 or more".
- **Neural Network:** close, but a little worse, slower, and a black box: we can't say how much each habit is worth.
- **Decision Tree:** predicts in steps, but the real link is a smooth straight line, so its errors are much bigger.
- **Naive Bayes:** predicts the grade without seeing the score, so it loses information and sometimes misses by two grades.
""")

# ======================================================================================
# Page 3: K-Means
# ======================================================================================
elif page == "Student groups (K-Means)":
    st.markdown('<div class="hero"><h1>Student groups with K-Means</h1>'
                '<p>Unsupervised learning: students are grouped by their habits only. Scores are added afterwards.</p></div>',
                unsafe_allow_html=True)
    dk = df.copy()
    dk["Group"] = M["group"]
    order = ["Balanced", "Calm but inactive", "Stressed & inactive", "Tired & screen-heavy"]
    palette = dict(zip(order, ["#2A78D6", "#EB6834", "#1BAF7A", "#EDA100"]))

    cols = st.columns(4)
    for col, g in zip(cols, order):
        sub = dk[dk["Group"] == g]
        with col:
            card(g, f"{sub['exam_score'].mean():.0f}", f"average score · {len(sub)} students<br>{GROUP_INFO[g]}")

    st.write("")
    fig = px.box(dk, x="Group", y="exam_score", color="Group", category_orders={"Group": order},
                 color_discrete_map=palette, labels={"exam_score": "Exam score", "Group": ""},
                 title="Exam score by group")
    fig.update_layout(height=460, showlegend=False, plot_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Average habits in each group")
    prof = dk.groupby("Group")[FEATURES + ["exam_score"]].mean().reindex(order).round(2)
    prof.columns = [NICE.get(c, "Exam score") for c in prof.columns]
    st.dataframe(prof.style.format("{:.2f}"), use_container_width=True)
    st.markdown("""
- The groups differ in **lifestyle** (sleep, exercise, screens, mental health), not in study hours, which are about the same everywhere.
- The best and worst groups are about **14 points** apart, but the score ranges **overlap a lot**.
- So clustering helps **describe** students, but to **predict** one student's score we use regression.
""")

# ======================================================================================
# Page 4: Data
# ======================================================================================
else:
    st.markdown('<div class="hero"><h1>About the data</h1>'
                '<p>1,000 students, their daily habits, their exam score and their grade.</p></div>',
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        card("Students", f"{len(df):,}")
    with c2:
        card("Habits used", "7", "of 15 columns")
    with c3:
        card("Average score", f"{df['exam_score'].mean():.1f}")
    with c4:
        card("Scored exactly 100", f"{(df['exam_score'] == 100).sum()}", "the exam's cap")

    st.write("")
    col_a, col_b = st.columns(2)
    with col_a:
        fig = px.histogram(df, x="exam_score", color="Grade", nbins=40, category_orders={"Grade": list("ABCD")},
                           color_discrete_map=GRADE_COLORS, title="Exam score distribution", barmode="stack",
                           labels={"exam_score": "Exam score"})
        for cut in (70, 80, 90):
            fig.add_vline(x=cut, line_dash="dash", line_color="#898781")
        fig.update_layout(height=420, plot_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    with col_b:
        corr = df[FEATURES + ["exam_score"]].corr()["exam_score"].drop("exam_score").sort_values()
        fig = go.Figure(go.Bar(x=corr.values, y=[NICE[c] for c in corr.index], orientation="h",
                               marker_color=[BLUE if v > 0 else ORANGE for v in corr.values],
                               text=[f"{v:+.2f}" for v in corr.values], textposition="outside"))
        fig.update_layout(title="Correlation with exam score", height=420, plot_bgcolor="white",
                          xaxis_range=[-0.35, 1])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sample of the data")
    st.dataframe(df.head(20), use_container_width=True, hide_index=True)

st.markdown('<div class="footer">Student Performance Prediction · Group DS2 · Supervised by Dr. Wael</div>',
            unsafe_allow_html=True)
