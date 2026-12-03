# Autor: Nahum Flores 0065

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

os.makedirs("datos", exist_ok=True)
np.random.seed(42)

monto_normal = np.random.normal(loc=150, scale=60, size=80).clip(10, 400)
hora_normal = np.random.normal(loc=14, scale=3, size=80).clip(8, 21)

monto_fraude = np.random.normal(loc=1800, scale=400, size=20).clip(900, 3000)
hora_fraude = np.random.normal(loc=3, scale=1.5, size=20).clip(0, 6)

montos = np.concatenate([monto_normal, monto_fraude])
horas = np.concatenate([hora_normal, hora_fraude])
etiquetas_reales = np.array([0] * 80 + [1] * 20)

etiquetas_semisupervisadas = np.full(100, -1)
indices_conocidos = [0, 1, 2, 3, 4, 80, 81, 82, 83, 84]
etiquetas_semisupervisadas[indices_conocidos] = etiquetas_reales[indices_conocidos]

df = pd.DataFrame({
    "Transaccion_ID": [f"TX-{i:03d}" for i in range(1, 101)],
    "Monto_USD": np.round(montos, 2),
    "Hora_Dia": np.round(horas, 1),
    "Etiqueta_Conocida": etiquetas_semisupervisadas
})

df.to_csv("datos/transacciones.csv", index=False)

print("Nahum Flores 0065")
print(df["Etiqueta_Conocida"].value_counts().rename({-1: "Sin Etiquetar (-1)", 0: "Normal (0)", 1: "Fraude (1)"}).to_string())

X = df[["Monto_USD", "Hora_Dia"]]
y_semi = df["Etiqueta_Conocida"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=False
)

modelo_semisupervisado.fit(X_escalado, y_semi)

df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Legítima", 1: "FRAUDE DETECTADO"})

print(df["Estado_Final"].value_counts().to_string())
print(df[(df["Etiqueta_Conocida"] == -1) & (df["Prediccion_Final"] == 1)].head(5).to_string(index=False))
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.scatterplot(
    data=df, x="Hora_Dia", y="Monto_USD",
    hue="Etiqueta_Conocida", palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=90, ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (90% Sin Etiquetar en Gris)")
axes[0].set_xlabel("Hora del Día (0 - 24 hrs)")
axes[0].set_ylabel("Monto de Transacción ($ USD)")

sns.scatterplot(
    data=df, x="Hora_Dia", y="Monto_USD",
    hue="Estado_Final", palette={"Legítima": "dodgerblue", "FRAUDE DETECTADO": "crimson"},
    s=90, ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Hora del Día (0 - 24 hrs)")
axes[1].set_ylabel("Monto de Transacción ($ USD)")

plt.tight_layout()
plt.show()

print("Nahum Flores 0065")
# Autor: Nahum Flores 0065