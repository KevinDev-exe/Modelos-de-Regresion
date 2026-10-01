# ============================================
# EJERCICIO 3: PREDICCIÓN DEL CONSUMO DE ENERGÍA
# ============================================
# Regresión lineal múltiple con scikit-learn
# Datos: DataLimpia/energia_limpio.csv (ya limpio, 10000 filas)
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

ARCHIVO_DATOS = "energia_limpio.csv"
NOMBRE_MODELO = "modelo_energia"

VARIABLES_INDEPENDIENTES = ["temperatura", "hora", "dia_semana"]
VARIABLE_DEPENDIENTE = "consumo_energia"

NOMBRES_DIAS = {
    1: "Lunes", 2: "Martes", 3: "Miércoles", 4: "Jueves",
    5: "Viernes", 6: "Sábado", 7: "Domingo",
}


# ============================================
# 1. CARGAR DATASET
# ============================================

df_energia = pd.read_csv(os.path.join(DIR_DATOS, ARCHIVO_DATOS))

print("DATOS DEL DATASET")
print(df_energia.head())

print("\nDimensiones:", df_energia.shape)


# ============================================
# 2. REVISAR INFORMACIÓN
# ============================================

print("\nInformación del dataset:")
print(df_energia.info())

print("\nDatos faltantes:")
print(df_energia.isnull().sum())

print("\nDatos duplicados:", df_energia.duplicated().sum())


# ============================================
# 3. LIMPIAR DATASET
# ============================================
# El archivo ya viene limpio desde el proceso ETL (DataLimpia).
# Se repiten aquí las validaciones para dejar constancia en el informe.

df_energia = df_energia.dropna()
df_energia = df_energia.drop_duplicates()

print("\nDatos después de la limpieza:", df_energia.shape)


# ============================================
# 4. DEFINIR X E Y
# ============================================

X = df_energia[VARIABLES_INDEPENDIENTES]
y = df_energia[VARIABLE_DEPENDIENTE]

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

model_energia = LinearRegression()


# ============================================
# 7. ENTRENAR MODELO
# ============================================

model_energia.fit(X_train, y_train)


# ============================================
# 8. PREDICCIONES
# ============================================

y_pred = model_energia.predict(X_test)


# ============================================
# 9. EVALUAR MODELO
# ============================================

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n===================================")
print("RESULTADOS DEL MODELO - ENERGÍA")
print("===================================")

print("MSE :", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R²  :", round(r2, 4))

print(
    f"\nEl error promedio de la predicción es de {rmse:.2f} kWh, "
    f"es decir {rmse / y_test.mean() * 100:.1f}% del consumo medio."
)


# ============================================
# 10. COEFICIENTES
# ============================================

coeficientes = pd.Series(
    model_energia.coef_,
    index=VARIABLES_INDEPENDIENTES
)

print("\n===================================")
print("COEFICIENTES")
print("===================================")

for variable in VARIABLES_INDEPENDIENTES:
    print("Coeficiente", variable + ":", round(model_energia.coef_[VARIABLES_INDEPENDIENTES.index(variable)], 4))

print("Intercepto:", round(model_energia.intercept_, 4))


# ============================================
# 11. ECUACIÓN
# ============================================

print("\n===================================")
print("ECUACIÓN DE REGRESIÓN")
print("===================================")

print("Consumo_Energia = " + " + ".join(
    f"{c:+.4f} * {v}" for c, v in zip(model_energia.coef_, VARIABLES_INDEPENDIENTES)
) + f" {model_energia.intercept_:+.4f}")


# ============================================
# 12. INTERPRETACIÓN DE LOS COEFICIENTES
# ============================================

print("\n===================================")
print("INTERPRETACIÓN DE LOS COEFICIENTES")
print("===================================")

diccionario = {
    "temperatura": "cada grado celsius más de temperatura",
    "hora": "cada hora más avanzada del día",
    "dia_semana": "cada día que se avanza en la semana (lunes = 1, domingo = 7)",
}

for variable in VARIABLES_INDEPENDIENTES:
    valor = model_energia.coef_[VARIABLES_INDEPENDIENTES.index(variable)]
    tendencia = "aumenta" if valor > 0 else "disminuye"
    print(
        f"- {variable}: por {diccionario[variable]}, el consumo {tendencia} "
        f"en promedio {abs(valor):.2f} kWh."
    )

print(
    f"\nEl intercepto ({model_energia.intercept_:.2f}) es el consumo estimado a 0 °C, "
    "hora 0 y lunes, combinación que no ocurre en la vida real. Sirve solo como "
    "referencia de la recta."
)


# ============================================
# 13. DETERMINAR VARIABLE CON MAYOR IMPACTO
# ============================================
# No se comparan los coeficientes crudos porque cada variable tiene una escala
# distinta: dia_semana va de 1 a 7 y temperatura de 11 a 38, así que sus
# coeficientes no son comparables entre sí. Se usan coeficientes
# estandarizados (beta) y correlación.

beta = coeficientes * X_train.std(ddof=0)
correlaciones = X_train.corrwith(y_train)

impacto = pd.DataFrame({
    "Coeficiente": coeficientes,
    "Beta estandarizado": beta,
    "Correlacion": correlaciones,
})

print("\n===================================")
print("IMPACTO DE LAS VARIABLES")
print("===================================")

print(impacto.round(4).sort_values("Beta estandarizado", key=abs, ascending=False))

variable_mayor_impacto = beta.abs().idxmax()

print("\nVariable con mayor impacto:", variable_mayor_impacto)
print(
    f"\nInterpretación: la {variable_mayor_impacto} es la variable que más influye en el "
    f"consumo de energía (beta estandarizado = {beta[variable_mayor_impacto]:.2f}, "
    f"correlación = {correlaciones[variable_mayor_impacto]:.4f}). Tiene más peso que la "
    f"segunda variable ({beta.abs().sort_values(ascending=False).index[1]}), lo que tiene "
    "sentido: el uso de heaters y aires acondicionados depende sobre todo del clima."
)

print(
    "\nAdvertencia sobre la hora: la hora del día es una variable cíclica, la hora 23 "
    "está más cerca de la hora 1 que de las 12. Un modelo lineal la trata como si fuera "
    "creciente, por eso el coeficiente de hora sale positivo. Una mejora sería "
    "codificarla con seno y coseno, pero el enunciado pide usarla directamente."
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


# 14.1 Relación de cada variable independiente con el consumo
for variable in VARIABLES_INDEPENDIENTES:

    plt.figure(figsize=(8, 5))

    plt.scatter(df_energia[variable], df_energia[VARIABLE_DEPENDIENTE], color="blue", alpha=0.3, s=12, label="Datos reales")
    plt.scatter(X_test[variable], y_test, color="red", s=25, label="Datos de prueba")
    plt.scatter(X_test[variable], y_pred, color="black", marker="x", s=40, label="Predicciones")

    plt.xlabel(variable)
    plt.ylabel("Consumo_Energia (kWh)")
    plt.title(f"{variable} vs Consumo_Energia")
    plt.legend()
    plt.grid(True)

    guardar_y_mostrar(f"{NOMBRE_MODELO}_{variable}.png")

# 14.2 Matriz de correlación
plt.figure(figsize=(6, 5))
matriz = df_energia.corr(numeric_only=True)
imagen = plt.imshow(matriz, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(imagen)
plt.xticks(range(len(matriz.columns)), matriz.columns, rotation=45, ha="right")
plt.yticks(range(len(matriz.columns)), matriz.columns)
plt.title("Matriz de correlación - Consumo de energía")
guardar_y_mostrar(f"{NOMBRE_MODELO}_correlacion.png")

# 14.3 Valor real vs valor predicho
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, color="blue", alpha=0.3, s=12, label="Predicciones")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", label="Ajuste perfecto")
plt.xlabel("Consumo real (kWh)")
plt.ylabel("Consumo predicho (kWh)")
plt.title("Consumo real vs Consumo predicho")
plt.legend()
plt.grid(True)

guardar_y_mostrar(f"{NOMBRE_MODELO}_real_vs_predicho.png")

# 14.4 Consumo promedio por hora y por día de la semana
por_hora = df_energia.groupby("hora")[VARIABLE_DEPENDIENTE].mean().reset_index()
por_dia = df_energia.groupby("dia_semana")[VARIABLE_DEPENDIENTE].mean().reset_index()
por_dia["nombre"] = por_dia["dia_semana"].map(NOMBRES_DIAS)

fig, ejes = plt.subplots(1, 2, figsize=(13, 5))

ejes[0].bar(por_hora["hora"], por_hora[VARIABLE_DEPENDIENTE], color="steelblue")
ejes[0].set_xlabel("Hora del día")
ejes[0].set_ylabel("Consumo medio (kWh)")
ejes[0].set_title("Consumo promedio por hora")
ejes[0].set_xticks(range(1, 25, 2))
ejes[0].grid(True, axis="y")

ejes[1].bar(por_dia["nombre"], por_dia[VARIABLE_DEPENDIENTE], color="indianred")
ejes[1].set_xlabel("Día de la semana")
ejes[1].set_ylabel("Consumo medio (kWh)")
ejes[1].set_title("Consumo promedio por día de la semana")
ejes[1].tick_params(axis="x", rotation=45)
ejes[1].grid(True, axis="y")

plt.tight_layout()
guardar_y_mostrar(f"{NOMBRE_MODELO}_perfiles.png")


# ============================================
# 15. PREDICCIÓN MANUAL
# ============================================

temperatura_nueva = 22.0
hora_nueva = 18
dia_nueva = 6

datos_nuevos = pd.DataFrame([{
    "temperatura": temperatura_nueva,
    "hora": hora_nueva,
    "dia_semana": dia_nueva,
}])

consumo_predicho = model_energia.predict(datos_nuevos)[0]

print("\n===================================")
print("PREDICCIÓN MANUAL")
print("===================================")
print(
    f"Temperatura: {temperatura_nueva} °C | Hora: {hora_nueva} | "
    f"Día: {dia_nueva} ({NOMBRES_DIAS[dia_nueva]})"
)
print(f"Consumo de energía predicho: {consumo_predicho:.2f} kWh")

# 15.1 Gráfica de la predicción sobre los datos reales
plt.figure(figsize=(8, 5))
plt.scatter(df_energia["temperatura"], df_energia[VARIABLE_DEPENDIENTE], color="blue", alpha=0.3, s=10, label="Datos reales")
plt.scatter(temperatura_nueva, consumo_predicho, color="red", marker="x", s=120,
            label=f"Predicción: {consumo_predicho:.1f} kWh")
plt.xlabel("Temperatura (°C)")
plt.ylabel("Consumo_Energia (kWh)")
plt.title("Predicción del consumo de energía")
plt.legend()
plt.grid(True)

guardar_y_mostrar(f"{NOMBRE_MODELO}_prediccion.png")


# ============================================
# 16. EXPORTAR MODELO
# ============================================

os.makedirs(DIR_MODELOS, exist_ok=True)
ruta_modelo = os.path.join(DIR_MODELOS, NOMBRE_MODELO + ".joblib")

joblib.dump(model_energia, ruta_modelo)

print("\n===================================")
print("EXPORTACIÓN DEL MODELO")
print("===================================")
print("Modelo guardado en:", ruta_modelo)
print("Tamaño del archivo:", os.path.getsize(ruta_modelo), "bytes")


# ============================================
# 17. VERIFICAR LA EXPORTACIÓN
# ============================================

modelo_cargado = joblib.load(ruta_modelo)
consumo_recuperado = modelo_cargado.predict(datos_nuevos)[0]

print("\nModelo cargado correctamente desde el archivo .joblib")
print("Predicción con el modelo cargado:", f"{consumo_recuperado:.2f} kWh")

diferencia = abs(consumo_recuperado - consumo_predicho)
print("Diferencia entre el modelo original y el cargado:", f"{diferencia:.10f}")

if diferencia < 1e-6:
    print("VERIFICACIÓN CORRECTA: el modelo exportado reproduce la predicción.")
else:
    print("ERROR: el modelo cargado no coincide con el original.")
