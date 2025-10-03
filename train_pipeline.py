# train_pipeline.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# 1) nạp dữ liệu
df = pd.read_csv("mushrooms.csv")
y = df["class"]
X = df.drop(columns=["class"])

# 2) chia tập
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)

# 3) pipeline: OHE + RandomForest
cat_cols = X.columns.tolist()
prep = ColumnTransformer([("ohe", OneHotEncoder(handle_unknown="ignore"), cat_cols)], remainder="drop")
pipe = Pipeline([("prep", prep), ("clf", RandomForestClassifier(n_estimators=300, random_state=42))])

# 4) huấn luyện
pipe.fit(Xtr, ytr)
print("Train done. Sample test accuracy:", pipe.score(Xte, yte))

# 5) lưu pipeline
joblib.dump({"pipeline": pipe, "columns": cat_cols}, "model.pkl")
print("Saved model.pkl")
