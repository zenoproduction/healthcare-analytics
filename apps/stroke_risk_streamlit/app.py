import os, joblib, streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Stroke Risk", layout="centered")
st.title("Stroke Risk")

MODEL_PATH = "apps/stroke_risk_streamlit/model.joblib"
FEATURES = ["age","hypertension","heart_disease","avg_glucose_level","bmi"]

if not os.path.exists(MODEL_PATH):
    st.info("⏳ Nessun modello trovato. Addestramento di un modello demo in corso...")
    url = ("https://gist.github.com/aishwarya8615/"
           "d2107f828d3f904839cbcb7eaa85bd04/raw/"
           "cec0340503d82d270821e03254993b6dede60afb/"
           "healthcare-dataset-stroke-data.csv")

    df = pd.read_csv(url)
    df = df.dropna(subset=["age","avg_glucose_level","bmi"])

    use = df[["age","hypertension","heart_disease","avg_glucose_level","bmi","stroke"]].copy()
    y = use["stroke"].astype(int)
    X = use.drop(columns=["stroke"]).astype({
        "age":"float64",
        "hypertension":"int64",
        "heart_disease":"int64",
        "avg_glucose_level":"float64",
        "bmi":"float64"
    })

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    st.success("✅ Modello addestrato e salvato.")

model: LogisticRegression = joblib.load(MODEL_PATH)

with st.form("inp"):
    age = st.slider("Age", 18, 90, 55)
    hypertension = st.selectbox("Hypertension", [0,1])
    heart_disease = st.selectbox("Heart disease", [0,1])
    avg_glucose_level = st.number_input("Avg glucose", 70.0, 300.0, 105.0)
    bmi = st.number_input("BMI", 10.0, 60.0, 27.5)
    submit = st.form_submit_button("Predict")

if submit:
    X = pd.DataFrame([{
        "age": float(age),
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
        "avg_glucose_level": float(avg_glucose_level),
        "bmi": float(bmi)
    }])

    if hasattr(model, "feature_names_in_"):
        X = X.reindex(columns=model.feature_names_in_, fill_value=0)
    else:
        X = X[FEATURES]

    prob = float(model.predict_proba(X)[0,1])
    st.metric("Estimated risk (prob.)", f"{prob:.2%}")

    coef = model.coef_[0]
    intercept = float(model.intercept_[0])
    x_vals = X.values[0]

    linear_term = float(intercept + np.dot(coef, x_vals))

    contributions = {feat: round(float(w)*float(v), 6) for feat, w, v in zip(X.columns, coef, x_vals)}
    contrib_df = pd.DataFrame({
        "feature": X.columns,
        "x_i": [float(v) for v in x_vals],
        "w_i": [float(w) for w in coef],
        "w_i * x_i": [float(c) for c in contributions.values()],
    })

    st.write("### 🔎 Dettaglio calcolo")
    st.markdown(f"""
    **Termine lineare** z: `{linear_term:.6f}`  
    **Probabilità stimata** p: `{prob:.6f}`
    """)

    st.write("#### Contributi per feature ( \(w_i \cdot x_i\) )")
    st.dataframe(contrib_df, use_container_width=True)

    st.write("#### Curva sigmoide e punto di previsione")
    z_min, z_max = linear_term - 6, linear_term + 6
    z = np.linspace(z_min, z_max, 400)
    sigmoid = 1 / (1 + np.exp(-z))

    fig, ax = plt.subplots(figsize=(5,3))
    ax.plot(z, sigmoid)
    ax.axvline(linear_term, linestyle="--", alpha=0.7)
    ax.scatter([linear_term], [prob], s=60)
    ax.set_xlabel("z = w0 + Σ w_i x_i")
    ax.set_ylabel("σ(z)")
    ax.set_title("Logistic (sigmoid) curve")
    st.pyplot(fig)

    st.caption("⚠️ Non usare per diagnosi o decisioni cliniche.")
