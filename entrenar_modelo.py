"""
Entrenamiento del modelo: ¿la beca es de Maestría o de Doctorado?
Dataset: Personas Beneficiarias de Becas S190 (2do. semestre 2025) - SECIHTI
Fuente: https://www.datos.gob.mx/dataset/personas_beneficiarias_becas_s190

Uso:  python entrenar_modelo.py s190_becas_2s_2025.csv
Genera: modelo.pkl, becas_limpio.csv, metricas.json
"""
import sys
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RUTA_CSV = sys.argv[1] if len(sys.argv) > 1 else "s190_becas_2s_2025.csv"

# ---------------- 1. Carga ----------------
df = pd.read_csv(RUTA_CSV, dtype={"cvu": str}, encoding="utf-8-sig")
print("Registros originales:", df.shape)

# ---------------- 2. Limpieza con pandas ----------------
# Solo becas de posgrado nacional, Maestría o Doctorado
df = df[df["modalidad"].str.contains("Posgrado Nacional", case=False)]
df = df[df["nivel_estudios"].isin(["Maestria", "Doctorado"])].copy()

# Quitar datos personales (privacidad): no se usan ni se publican
df = df.drop(columns=["cvu", "nombre", "apellido1", "apellido2"])

# Fechas -> año y mes de inicio de la beca
df["inicio_beca"] = pd.to_datetime(df["inicio_beca"], errors="coerce")
df = df.dropna(subset=["inicio_beca"])
df["anio_inicio"] = df["inicio_beca"].dt.year
df["mes_inicio"] = df["inicio_beca"].dt.month

# Quitar registros sin dato y espacios sobrantes
for col in ["area_conocimiento", "entidad", "institucion"]:
    df[col] = df[col].astype(str).str.strip()
df = df[(df["area_conocimiento"] != "Sin Dato") & (df["entidad"] != "Sin Dato")]

# Variable objetivo: 1 = Doctorado, 0 = Maestría
df["es_doctorado"] = (df["nivel_estudios"] == "Doctorado").astype(int)

# Variables de entrada (X). NO usamos programa, convocatoria, importe ni fecha de fin:
# el nombre del programa y la duración de la beca revelan directamente el grado (fuga de datos).
CATEGORICAS = ["area_conocimiento", "entidad", "institucion"]
NUMERICAS = ["anio_inicio", "mes_inicio"]
X = df[CATEGORICAS + NUMERICAS]
y = df["es_doctorado"]
print("Registros limpios:", X.shape, "| % Doctorado:", round(y.mean() * 100, 1))

# ---------------- 3. Modelo ----------------
preprocesador = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5), CATEGORICAS)],
    remainder="passthrough",
)
modelo = Pipeline([
    ("pre", preprocesador),
    ("rf", RandomForestClassifier(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=42)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
modelo.fit(X_train, y_train)
pred = modelo.predict(X_test)

acc = accuracy_score(y_test, pred)
base = max(y_test.mean(), 1 - y_test.mean())
cv = cross_val_score(modelo, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="accuracy")

print(f"\nAccuracy en prueba: {acc:.4f}")
print(f"Validación cruzada (5 folds): {cv.mean():.4f} ± {cv.std():.4f}")
print(f"Línea base (adivinar siempre la clase mayoritaria): {base:.4f}")
print(classification_report(y_test, pred, target_names=["Maestría", "Doctorado"]))
print("Matriz de confusión:\n", confusion_matrix(y_test, pred))

# ---------------- 4. Exportar ----------------
# Importancia de cada variable (se suman las columnas one-hot de cada variable original)
nombres = modelo.named_steps["pre"].get_feature_names_out()
importancias = pd.Series(modelo.named_steps["rf"].feature_importances_, index=nombres)
importancia_var = {}
for var in CATEGORICAS + NUMERICAS:
    importancia_var[var] = round(float(importancias[[n for n in nombres if n.startswith((f"cat__{var}_", f"remainder__{var}"))]].sum()), 4)
print("Importancia de variables:", importancia_var)

reporte = classification_report(y_test, pred, target_names=["Maestría", "Doctorado"], output_dict=True)
joblib.dump(modelo, "modelo.pkl", compress=3)
df[CATEGORICAS + NUMERICAS + ["nivel_estudios"]].to_csv("becas_limpio.csv", index=False)
json.dump(
    {"accuracy": round(acc, 4), "cv_media": round(cv.mean(), 4), "linea_base": round(base, 4),
     "registros": int(len(df)), "pct_doctorado": round(float(y.mean()), 4),
     "cv_std": round(cv.std(), 4),
     "matriz_confusion": confusion_matrix(y_test, pred).tolist(),
     "importancia": importancia_var,
     "reporte": {k: {m: round(v, 4) for m, v in reporte[k].items()} for k in ["Maestría", "Doctorado"]}},
    open("metricas.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False,
)
print("\nListo: modelo.pkl, becas_limpio.csv y metricas.json")
