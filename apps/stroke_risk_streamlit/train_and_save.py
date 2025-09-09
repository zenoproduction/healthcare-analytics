import os, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

URL = ("https://gist.github.com/aishwarya8615/"
       "d2107f828d3f904839cbcb7eaa85bd04/raw/"
       "cec0340503d82d270821e03254993b6dede60afb/"
       "healthcare-dataset-stroke-data.csv")

df = pd.read_csv(URL)
df = df.dropna(subset=["age","avg_glucose_level","bmi"])
use = df[["age","hypertension","heart_disease","avg_glucose_level","bmi","stroke"]].copy()

y = use["stroke"].astype(int)
X = use.drop(columns=["stroke"]).astype({
    "age":"float64", "hypertension":"int64", "heart_disease":"int64",
    "avg_glucose_level":"float64", "bmi":"float64"
})

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=42
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

os.makedirs("apps/stroke_risk_streamlit", exist_ok=True)
joblib.dump(model, "apps/stroke_risk_streamlit/model.joblib")
print("✅ Modello salvato in apps/stroke_risk_streamlit/model.joblib")
