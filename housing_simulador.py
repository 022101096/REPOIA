import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

df = pd.read_csv("housing.csv")
df = df.dropna().reset_index(drop=True)

X = df.drop(columns=["median_house_value"])
y = df["median_house_value"]

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

preprocessor = ColumnTransformer([
    ("num", "passthrough", numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Pipeline([
    ("prep", preprocessor),
    ("reg", LinearRegression()),
])

model.fit(X_train, y_train)

y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

reg = model.named_steps["reg"]
feature_names = numeric_cols + model.named_steps["prep"].named_transformers_["cat"].get_feature_names_out().tolist()
coefs = dict(zip(feature_names, reg.coef_))

print("=" * 60)
print("REGRESION LINEAL MULTIPLE - HOUSING")
print("=" * 60)
print(f"Muestras de entrenamiento: {len(X_train)}")
print(f"Muestras de prueba:        {len(X_test)}")
print(f"Numero de descriptores x:  {len(feature_names)}")
print(f"Intercepto (b0):           {reg.intercept_:,.2f}")
print()
print("Ecuacion: y = b0 + b1*x1 + b2*x2 + ... + bn*xn")
print()
print("Coeficientes (b):")
for name, c in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
    print(f"  {name:<35} {c:>14,.6f}")
print()
print("METRICAS EN ENTRENAMIENTO:")
print(f"  R2:  {r2_score(y_train, y_pred_train):.4f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_train, y_pred_train)):,.2f}")
print(f"  MAE:  {mean_absolute_error(y_train, y_pred_train):,.2f}")
print()
print("METRICAS EN PRUEBA:")
print(f"  R2:   {r2_score(y_test, y_pred_test):.4f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):,.2f}")
print(f"  MAE:  {mean_absolute_error(y_test, y_pred_test):,.2f}")
print("=" * 60)

import sys

def predecir(values):
    pred = model.predict(pd.DataFrame([values]))[0]
    print()
    print(f"  PREDICCION DEL VALOR MEDIANO DE LA CASA: ${pred:,.2f}")

if len(sys.argv) > 1:
    args = [a for a in sys.argv[1:] if a.startswith("--")]
    if args:
        values = {}
        for a in args:
            k, v = a[2:].split("=", 1)
            values[k] = float(v) if k != "ocean_proximity" else v
        for col in numeric_cols + cat_cols:
            values.setdefault(col, X[col].median() if col in numeric_cols else "INLAND")
        predecir(values)
        sys.exit()

print("\nSIMULADOR: ingresa los valores de los descriptores (Enter para usar la mediana)")
values = {}
for col in numeric_cols:
    default = X[col].median()
    raw = input(f"  {col} [{default:.1f}]: ").strip()
    values[col] = float(raw) if raw else default

print("  ocean_proximity:", X["ocean_proximity"].unique().tolist())
raw = input("  ocean_proximity [INLAND]: ").strip()
values["ocean_proximity"] = raw if raw else "INLAND"

predecir(values)