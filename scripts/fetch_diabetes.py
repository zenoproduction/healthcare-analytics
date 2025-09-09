import pandas as pd, os
os.makedirs("data/raw", exist_ok=True)
url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
df = pd.read_csv(url)
df.to_csv("data/raw/diabetes.csv", index=False)
print("Saved data/raw/diabetes.csv")
