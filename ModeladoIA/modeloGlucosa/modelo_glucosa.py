# ============================================
# EJERCICIO 2: PREDICCIÓN DEL NIVEL DE GLUCOSA
# ============================================
# Regresión lineal múltiple con scikit-learn
# Datos: DataLimpia/glucosa_limpio.csv (ya limpio, 2000 filas)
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

ARCHIVO_DATOS = "glucosa_limpio.csv"
NOMBRE_MODELO = "modelo_glucosa"

VARIABLES_INDEPENDIENTES = ["edad", "imc", "actividad_fisica"]
VARIABLE_DEPENDIENTE = "nivel_glucosa"


# ============================================
# 1. CARGAR DATASET
# ============================================

df_glucosa = pd.read_csv(os.path.join(DIR_DATOS, ARCHIVO_DATOS))

print("DATOS DEL DATASET")
print(df_glucosa.head())

print("\nDimensiones:", df_glucosa.shape)


# ============================================
# 2. REVISAR INFORMACIÓN
# ============================================

print("\nInformación del dataset:")
print(df_glucosa.info())

print("\nDatos faltantes:")
print(df_glucosa.isnull().sum())

print("\nDatos duplicados:", df_glucosa.duplicated().sum())


# ============================================
# 3. LIMPIAR DATASET
# ============================================
# El archivo ya viene limpio desde el proceso ETL (DataLimpia).
# Se repiten aquí las validaciones para dejar constancia en el informe.

df_glucosa = df_glucosa.dropna()
df_glucosa = df_glucosa.drop_duplicates()

print("\nDatos después de la limpieza:", df_glucosa.shape)


# ============================================
# 4. DEFINIR X E Y
# ============================================

X = df_glucosa[VARIABLES_INDEPENDIENTES]
y = df_glucosa[VARIABLE_DEPENDIENTE]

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

model_glucosa = LinearRegression()


# ============================================
# 7. ENTRENAR MODELO
# ============================================

model_glucosa.fit(X_train, y_train)


# ============================================
# 8. PREDICCIONES
# ============================================

y_pred = model_glucosa.predict(X_test)


# ============================================
# 9. EVALUAR MODELO
# ============================================

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n===================================")
print("RESULTADOS DEL MODELO - GLUCOSA")
print("===================================")

print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R²  :", round(r2, 4))

print(
    f"\nEl error promedio de la predicción es de {rmse:.2f} mg/dL, "
    f"es decir {rmse / y_test.mean() * 100:.1f}% del valor medio de la glucosa."
)


# ============================================
# 10. COEFICIENTES
# ============================================

coeficientes = pd.Series(
    model_glucosa.coef_,
    index=VARIABLES_INDEPENDIENTES
)

print("\n===================================")
print("COEFICIENTES")
print("===================================")

for variable in VARIABLES_INDEPENDIENTES:
    print("Coeficiente", variable + ":", round(model_glucosa.coef_[VARIABLES_INDEPENDIENTES.index(variable)], 4))

print("Intercepto:", round(model_glucosa.intercept_, 4))


# ============================================
# 11. ECUACIÓN
# ============================================

print("\n===================================")
print("ECUACIÓN DE REGRESIÓN")
print("===================================")

print("Nivel_Glucosa = " + " + ".join(
    f"{c:+.4f} * {v}" for c, v in zip(model_glucosa.coef_, VARIABLES_INDEPENDIENTES)
) + f" {model_glucosa.intercept_:+.4f}")


# ============================================
# 12. INTERPRETACIÓN DE LOS COEFICIENTES
# ============================================

print("\n===================================")
print("INTERPRETACIÓN DE LOS COEFICIENTES")
print("===================================")

diccionario = {
    "edad": "cada año adicional de edad del paciente",
    "imc": "cada punto de índice de masa corporal",
    "actividad_fisica": "cada hora semanal adicional de ejercicio",
}

for variable in VARIABLES_INDEPENDIENTES:
    valor = model_glucosa.coef_[VARIABLES_INDEPENDIENTES.index(variable)]
    tendencia = "aumenta" if valor > 0 else "disminuye"
    print(
        f"- {variable}: por {diccionario[variable]}, el nivel de glucosa "
        f"{tendencia} en promedio {abs(valor):.2f} mg/dL."
    )

print(
    f"\nEl intercepto ({model_glucosa.intercept_:.2f}) corresponde a una glucosa estimada "
    "con edad, IMC y actividad en cero. No es un valor de glucosa físicamente "
    "posible, solo es el punto donde la recta del modelo corta el eje."
)


# ============================================
# 13. VARIABLE CON MAYOR IMPACTO
# ============================================
# No se comparan los coeficientes crudos porque cada variable tiene una escala
# distinta: actividad_fisica va de 0 a 9 y edad de 20 a 79, así que sus
# coeficientes no son comparables entre sí. Se usan coeficientes
# estandarizados (beta) y correlación.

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

variable_mayor_impacto = beta.abs().idxmax()

print("\nVariable con mayor impacto:", variable_mayor_impacto)
print(
    f"\nInterpretación: la variable {variable_mayor_impacto} es la que más influye en el "
    f"nivel de glucosa (beta estandarizado = {beta[variable_mayor_impacto]:.2f} y "
    f"correlación = {correlaciones[variable_mayor_impacto]:.4f})."
)

print(
    "\nOjo con comparar coeficientes crudos: el coeficiente de actividad_fisica "
    f"({model_glucosa.coef_[2]:.2f}) es el más grande en valor absoluto, pero eso NO "
    "significa que sea la variable más importante, porque esa variable solo varía "
    "entre 0 y 9 horas. Al estandarizar, la edad queda muy por encima."
)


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


# 14.1 Relación de cada variable independiente con el nivel de glucosa
for variable in VARIABLES_INDEPENDIENTES:

    plt.figure(figsize=(8, 5))

    plt.scatter(df_glucosa[variable], df_glucosa[VARIABLE_DEPENDIENTE], color="blue", alpha=0.5, label="Datos reales")
    plt.scatter(X_test[variable], y_test, color="red", s=25, label="Datos de prueba")
    plt.scatter(X_test[variable], y_pred, color="black", marker="x", s=40, label="Predicciones")

    plt.xlabel(variable)
    plt.ylabel("Nivel_Glucosa (mg/dL)")
    plt.title(f"{variable} vs Nivel_Glucosa")
    plt.legend()
    plt.grid(True)

    guardar_y_mostrar(f"{NOMBRE_MODELO}_{variable}.png")

# 14.2 Valor real vs valor predicho
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color="blue", alpha=0.5, label="Predicciones")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", label="Ajuste perfecto")
plt.xlabel("Glucosa real (mg/dL)")
plt.ylabel("Glucosa predicha (mg/dL)")
plt.title("Glucosa real vs Glucosa predicha")
plt.legend()
plt.grid(True)

guardar_y_mostrar(f"{NOMBRE_MODELO}_real_vs_predicho.png")


# ============================================
# 15. PREDICCIÓN MANUAL
# ============================================

edad_nueva = 45
imc_nuevo = 27.5
actividad_nueva = 3

datos_nuevos = pd.DataFrame([{
    "edad": edad_nueva,
    "imc": imc_nuevo,
    "actividad_fisica": actividad_nueva,
}])

glucosa_predicha = model_glucosa.predict(datos_nuevos)[0]

print("\n===================================")
print("PREDICCIÓN MANUAL")
print("===================================")
print(f"Edad: {edad_nueva} | IMC: {imc_nuevo} | Actividad física: {actividad_nueva} h/semana")
print(f"Nivel de glucosa predicho: {glucosa_predicha:.2f} mg/dL")

# 15.1 Gráfica de la predicción sobre los datos reales
plt.figure(figsize=(8, 5))
plt.scatter(df_glucosa["edad"], df_glucosa[VARIABLE_DEPENDIENTE], color="blue", alpha=0.5, label="Datos reales")
plt.scatter(edad_nueva, glucosa_predicha, color="red", marker="x", s=120,
            label=f"Predicción: {glucosa_predicha:.1f} mg/dL")
plt.xlabel("Edad")
plt.ylabel("Nivel_Glucosa (mg/dL)")
plt.title("Predicción del nivel de glucosa")
plt.legend()
plt.grid(True)

guardar_y_mostrar(f"{NOMBRE_MODELO}_prediccion.png")


# ============================================
# 16. EXPORTAR MODELO
# ============================================

os.makedirs(DIR_MODELOS, exist_ok=True)
ruta_modelo = os.path.join(DIR_MODELOS, NOMBRE_MODELO + ".joblib")

joblib.dump(model_glucosa, ruta_modelo)

print("\n===================================")
print("EXPORTACIÓN DEL MODELO")
print("===================================")
print("Modelo guardado en:", ruta_modelo)
print("Tamaño del archivo:", os.path.getsize(ruta_modelo), "bytes")


# ============================================
# 17. VERIFICAR LA EXPORTACIÓN
# ============================================

modelo_cargado = joblib.load(ruta_modelo)
glucosa_recuperada = modelo_cargado.predict(datos_nuevos)[0]

print("\nModelo cargado correctamente desde el archivo .joblib")
print("Predicción con el modelo cargado:", f"{glucosa_recuperada:.2f} mg/dL")

diferencia = abs(glucosa_recuperada - glucosa_predicha)
print("Diferencia entre el modelo original y el cargado:", f"{diferencia:.10f}")

if diferencia < 1e-6:
    print("VERIFICACIÓN CORRECTA: el modelo exportado reproduce la predicción.")
else:
    print("ERROR: el modelo cargado no coincide con el original.")
