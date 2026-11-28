# 📈 Modelos de Regresión — Laboratorio de Minería de Datos

Modelado predictivo de **tres datasets** con **regresión lineal múltiple**, siguiendo la metodología **CRISP-DM**: limpieza de datos (ETL), entrenamiento, evaluación y una **página web** para hacer predicciones.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PySpark](https://img.shields.io/badge/ETL-PySpark-E25A1C?logo=apachespark&logoColor=white)
![Flask](https://img.shields.io/badge/Web-Flask-000000?logo=flask&logoColor=white)

## 📊 Resultados

| Ejercicio | Registros | RMSE | R² | Variable de mayor impacto |
|---|---|---|---|---|
| 💵 Dólar | 500 | 49.68 | **0.9950** | `Dia` |
| 🩸 Glucosa | 2 000 | 14.94 | **0.6992** | `Edad` |
| ⚡ Energía | 10 000 | 20.68 | **0.8965** | `Temperatura` |

Los tres modelos quedaron exportados (`.joblib`) y se pueden usar desde la interfaz web.

## 🔄 Proceso

1. **Limpieza (ETL con PySpark):** los datos llegaron sucios. En lugar de borrar filas se aplicó **winsorización** (IQR × 1.5) para conservar todas las muestras.
2. **Modelado:** división 80 % / 20 %, `LinearRegression` de scikit-learn y métricas MSE, RMSE y R².
3. **Evaluación:** comparación de los tres modelos y de la variable que más influye en cada uno.
4. **Despliegue:** página web donde ingresas los valores y obtienes la predicción.

El detalle completo está en [`INFORME_LABORATORIO.md`](INFORME_LABORATORIO.md).

## 📁 Estructura

```
Modelos-de-Regresion/
├── DataSucia/                  # Datasets originales
├── DataLimpia/                 # Datasets después del ETL
├── Limpieza-ETL/               # Pipeline ETL (extract → transform → load)
├── ModeladoIA/
│   ├── modeloDolar/
│   ├── modeloEnergia/
│   └── modeloGlucosa/
├── PaginaWeb-RegrecionLineal/  # Interfaz web de predicciones
└── INFORME_LABORATORIO.md      # Informe completo
```

## ▶️ Cómo correr la página web

```bash
cd PaginaWeb-RegrecionLineal
python app.py
```

Luego abre en el navegador: **http://127.0.0.1:5000**

---

Trabajo universitario de **Minería de Datos** · Hecho por **Kevin Yamid Agreda Pianda**
