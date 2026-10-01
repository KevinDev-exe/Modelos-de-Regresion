import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAIZ_LAB = os.path.dirname(BASE_DIR)

DIR_SUCIA = os.path.join(RAIZ_LAB, "DataSucia")
DIR_LIMPIA = os.path.join(RAIZ_LAB, "DataLimpia")
REPORTE_CALIDAD = os.path.join(BASE_DIR, "reporte_calidad_etl.txt")

SHUFFLE_PARTITIONS = "4"
MULTIPLICADOR_IQR = 1.5
ESTRATEGIA_OUTLIERS = "winsorize"

DATASETS = [
    {
        "nombre": "dolar",
        "archivo": "dolar_data.csv",
        "salida": "dolar_limpio.csv",
        "titulo": "Ejercicio 1 - Prediccion del precio del dolar",
        "variable_objetivo": "precio_dolar",
        "clave": ["dia"],
        "orden": ["dia"],
        "requeridos": ["dia", "inflacion", "tasa_interes", "precio_dolar"],
        "enteros": ["dia"],
        "decimales": {"inflacion": 6, "tasa_interes": 6, "precio_dolar": 2},
        "rangos": {
            "dia": (1.0, 100000.0),
            "inflacion": (0.0, 100.0),
            "tasa_interes": (0.0, 100.0),
            "precio_dolar": (1.0, 10000000.0),
        },
        "outliers": ["inflacion", "tasa_interes", "precio_dolar"],
    },
    {
        "nombre": "energia",
        "archivo": "energia_data.csv",
        "salida": "energia_limpio.csv",
        "titulo": "Ejercicio 3 - Prediccion del consumo de energia electrica",
        "variable_objetivo": "consumo_energia",
        "clave": [],
        "orden": ["hora", "dia_semana"],
        "requeridos": ["temperatura", "hora", "dia_semana", "consumo_energia"],
        "enteros": ["hora", "dia_semana"],
        "decimales": {"temperatura": 2, "consumo_energia": 2},
        "rangos": {
            "hora": (1.0, 24.0),
            "dia_semana": (1.0, 7.0),
            "temperatura": (-20.0, 60.0),
            "consumo_energia": (0.0, 100000.0),
        },
        "outliers": ["temperatura", "consumo_energia"],
    },
    {
        "nombre": "glucosa",
        "archivo": "glucosa_data.csv",
        "salida": "glucosa_limpio.csv",
        "titulo": "Ejercicio 2 - Prediccion del nivel de glucosa en sangre",
        "variable_objetivo": "nivel_glucosa",
        "clave": [],
        "orden": ["edad", "imc", "actividad_fisica"],
        "requeridos": ["edad", "imc", "actividad_fisica", "nivel_glucosa"],
        "enteros": ["edad", "actividad_fisica"],
        "decimales": {"imc": 2, "nivel_glucosa": 2},
        "rangos": {
            "edad": (1.0, 120.0),
            "imc": (10.0, 70.0),
            "actividad_fisica": (0.0, 168.0),
            "nivel_glucosa": (20.0, 600.0),
        },
        "outliers": ["imc", "nivel_glucosa"],
    },
]
