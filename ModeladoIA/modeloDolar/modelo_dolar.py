# ============================================
# EJERCICIO 1: PREDICCIÓN DEL PRECIO DEL DÓLAR
# ============================================
# Regresión lineal múltiple con scikit-learn
# Datos: DataLimpia/dolar_limpio.csv (ya limpio, 500 filas)
# Exporta el modelo entrenado en ModeladoIA/modelosExportados

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ============================================
# 0. RUTAS
# ============================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAIZ_LAB = os.path.dirname(BASE_DIR)
DIR_DATOS = os.path.join(RAIZ_LAB, "DataLimpia")
DIR_MODELOS = os.path.join(BASE_DIR, "modelosExportados")
DIR_GRAFICOS = os.path.dirname(os.path.abspath(__file__))

ARCHIVO_DATOS = "dolar_limpio.csv"
NOMBRE_MODELO = "modelo_dolar"

VARIABLES_INDEPENDIENTES = ["dia", "inflacion", "tasa_interes"]
VARIABLE_DEPENDIENTE = "precio_dolar"


# ============================================
# 1. CARGAR DATASET
# ============================================

df_dolar = pd.read_csv(os.path.join(DIR_DATOS, ARCHIVO_DATOS))

print("DATOS DEL DATASET")
print(df_dolar.head())

print("\nDimensiones:", df_dolar.shape)


# ============================================
# 2. REVISAR INFORMACIÓN
# ============================================

print("\nInformación del dataset:")
print(df_dolar.info())

print("\nDatos faltantes:")
print(df_dolar.isnull().sum())

print("\nDatos duplicados:", df_dolar.duplicated().sum())


# ============================================
# 3. LIMPIAR DATASET
# ============================================
# El archivo ya viene limpio desde el proceso ETL (DataLimpia).
# Se repiten aquí las validaciones para dejar constancia en el informe.

df_dolar = df_dolar.dropna()
df_dolar = df_dolar.drop_duplicates()

print("\nDatos después de la limpieza:", df_dolar.shape)


# ============================================
# 4. DEFINIR X E Y
# ============================================

X = df_dolar[VARIABLES_INDEPENDIENTES]
y = df_dolar[VARIABLE_DEPENDIENTE]

print("\nVariables independientes X:")
print(X.head())

print("\nVariable dependiente Y:")
print(y.head())


# ============================================
# 5. DIVIDIR DATOS
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nDatos de entrenamiento:", X_train.shape)
print("Datos de prueba:", X_test.shape)


# ============================================
# 6. CREAR MODELO
# ============================================

model_dolar = LinearRegression()


# ============================================
# 7. ENTRENAR MODELO
# ============================================

model_dolar.fit(X_train, y_train)


# ============================================
# 8. REALIZAR PREDICCIONES
# ============================================

y_pred = model_dolar.predict(X_test)


# ============================================
# 9. EVALUAR MODELO
# ============================================

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n===================================")
print("RESULTADOS DEL MODELO - DÓLAR")
print("===================================")

print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R²  :", round(r2, 4))


# ============================================
# 10. COEFICIENTES
# ============================================

coeficientes = pd.Series(
    model_dolar.coef_,
    index=VARIABLES_INDEPENDIENTES
)

print("\n===================================")
print("COEFICIENTES")
print("===================================")

for variable in VARIABLES_INDEPENDIENTES:
    print("Coeficiente", variable + ":", round(model_dolar.coef_[VARIABLES_INDEPENDIENTES.index(variable)], 4))

print("Intercepto:", round(model_dolar.intercept_, 4))


# ============================================
# 11. ECUACIÓN DEL MODELO
# ============================================

print("\n===================================")
print("ECUACIÓN DE REGRESIÓN")
print("===================================")

print("Precio_Dolar = " + " + ".join(
    f"{c:+.4f} * {v}" for c, v in zip(model_dolar.coef_, VARIABLES_INDEPENDIENTES)
) + f" {model_dolar.intercept_:+.4f}")


# ============================================
# 12. INTERPRETACIÓN DE LOS COEFICIENTES
# ============================================

print("\n===================================")
print("INTERPRETACIÓN DE LOS COEFICIENTES")
print("===================================")

diccionario = {
    "dia": "el paso de un día",
    "inflacion": "un punto porcentual de inflación",
    "tasa_interes": "un punto porcentual de tasa de interés",
}

for variable in VARIABLES_INDEPENDIENTES:
    valor = model_dolar.coef_[VARIABLES_INDEPENDIENTES.index(variable)]
    tendencia = "aumenta" if valor > 0 else "disminuye"
    print(
        f"- {variable}: por cada unidad de {variable} ({diccionario[variable]}), "
        f"el precio del dólar {tendencia} en promedio {abs(valor):,.2f} COP."
    )

print(
    f"\nEl intercepto ({model_dolar.intercept_:,.2f}) es el precio estimado del dólar "
    "en el día 0, con inflación y tasa de interés en cero. Es un valor de referencia "
    "matemático, no un precio real, porque fuera del rango observado (día 1 a 500) el "
    "modelo extrapola."
)

print(
    "\nAdvertencia: el precio del dólar es una serie que crece con el tiempo, por eso "
    "la variable Dia explica casi todo el modelo (R² = "
    f"{r2:.4f}). Inflación y tasa de interés apenas aportan; con este modelo no es "
    "posible afirmar que macroeconomía y precio estén fuertemente relacionados."
)


# ============================================
# 13. IMPORTANCIA DE LAS VARIABLES
# ============================================
# No se comparan los coeficientes crudos porque cada variable tiene una escala
# distinta. Se usan coeficientes estandarizados (beta) y correlación.

beta = coeficientes * X_train.std(ddof=0)
correlaciones = X_train.corrwith(y_train)

importancia = pd.DataFrame({
    "Coeficiente": coeficientes,
    "Beta estandarizado": beta,
    "Correlacion": correlaciones,
})

print("\n===================================")
print("IMPORTANCIA DE LAS VARIABLES")
print("===================================")

print(importancia.round(4).sort_values("Beta estandarizado", key=abs, ascending=False))

print("\nVariable con mayor impacto:", beta.abs().idxmax())


# ============================================
# 14. GRÁFICAS
# ============================================


def guardar_y_mostrar(nombre):
    ruta = os.path.join(DIR_GRAFICOS, nombre)
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    print("  -> Grafico guardado:", nombre)
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "ps", "svg", "template"):
        plt.show()
    plt.close()


# 14.1 Relación de cada variable independiente con el precio del dólar
for variable in VARIABLES_INDEPENDIENTES:

    plt.figure(figsize=(8, 5))

    plt.scatter(df_dolar[variable], df_dolar[VARIABLE_DEPENDIENTE], color="blue", alpha=0.6, label="Datos reales")
    plt.scatter(X_test[variable], y_test, color="red", s=25, label="Datos de prueba")
    plt.scatter(X_test[variable], y_pred, color="black", marker="x", s=40, label="Predicciones")

    plt.xlabel(variable)
    plt.ylabel("Precio_Dolar (COP)")
    plt.title(f"{variable} vs Precio_Dolar")
    plt.legend()
    plt.grid(True)

    guardar_y_mostrar(f"{NOMBRE_MODELO}_{variable}.png")

# 14.2 Valor real vs valor predicho
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color="blue", alpha=0.6, label="Predicciones")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", label="Ajuste perfecto")
plt.xlabel("Precio real (COP)")
plt.ylabel("Precio predicho (COP)")
plt.title("Precio real vs Precio predicho")
plt.legend()
plt.grid(True)

guardar_y_mostrar(f"{NOMBRE_MODELO}_real_vs_predicho.png")


# ============================================
# 15. PREDICCIÓN MANUAL
# ============================================

dia_nuevo = 520
inflacion_nueva = 0.0215
tasa_nueva = 5.10

datos_nuevos = pd.DataFrame([{
    "dia": dia_nuevo,
    "inflacion": inflacion_nueva,
    "tasa_interes": tasa_nueva,
}])

precio_predicho = model_dolar.predict(datos_nuevos)[0]

print("\n===================================")
print("PREDICCIÓN MANUAL")
print("===================================")
print(f"Día: {dia_nuevo} | Inflación: {inflacion_nueva} | Tasa de interés: {tasa_nueva}")
print(f"Precio del dólar predicho: {precio_predicho:,.2f} COP")

# 15.1 Gráfica de la predicción sobre los datos reales
plt.figure(figsize=(8, 5))
plt.scatter(df_dolar["dia"], df_dolar[VARIABLE_DEPENDIENTE], color="blue", alpha=0.5, label="Datos reales")
plt.scatter(dia_nuevo, precio_predicho, color="red", marker="x", s=120,
            label=f"Predicción: {precio_predicho:,.0f} COP")
plt.xlabel("Dia")
plt.ylabel("Precio_Dolar (COP)")
plt.title("Predicción del precio del dólar")
plt.legend()
plt.grid(True)

guardar_y_mostrar(f"{NOMBRE_MODELO}_prediccion.png")


# ============================================
# 16. EXPORTAR MODELO
# ============================================

os.makedirs(DIR_MODELOS, exist_ok=True)
ruta_modelo = os.path.join(DIR_MODELOS, NOMBRE_MODELO + ".joblib")

joblib.dump(model_dolar, ruta_modelo)

print("\n===================================")
print("EXPORTACIÓN DEL MODELO")
print("===================================")
print("Modelo guardado en:", ruta_modelo)
print("Tamaño del archivo:", os.path.getsize(ruta_modelo), "bytes")


# ============================================
# 17. VERIFICAR LA EXPORTACIÓN
# ============================================
# Se carga el modelo desde el archivo para comprobar que sirve en otra aplicación.

modelo_cargado = joblib.load(ruta_modelo)
precio_recuperado = modelo_cargado.predict(datos_nuevos)[0]

print("\nModelo cargado correctamente desde el archivo .joblib")
print("Predicción con el modelo cargado:", f"{precio_recuperado:,.2f} COP")

diferencia = abs(precio_recuperado - precio_predicho)
print("Diferencia entre el modelo original y el cargado:", f"{diferencia:.10f}")

if diferencia < 1e-6:
    print("VERIFICACIÓN CORRECTA: el modelo exportado reproduce la predicción.")
else:
    print("ERROR: el modelo cargado no coincide con el original.")
