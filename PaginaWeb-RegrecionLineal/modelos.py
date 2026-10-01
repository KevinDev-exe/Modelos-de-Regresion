"""Definición de los tres ejercicios: variables, rangos y carga de modelos.

Este módulo concentra la información de los modelos para que la aplicación web
no tenga que repetirla y para que el formulario y el modelo siempre usen las
mismas variables y en el mismo orden.
"""

import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

# Rutas calculadas desde la ubicacion de este archivo:
#   .../LaboratorioModelado/PaginaWeb-RegrecionLineal/modelos.py
# BASE_DIR -> .../LaboratorioModelado, donde estan DataLimpia y ModeladoIA.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_DATOS = os.path.join(BASE_DIR, "DataLimpia")
DIR_MODELOS = os.path.join(BASE_DIR, "ModeladoIA", "modelosExportados")


# Rango observado en cada variable dentro de los datos de entrenamiento.
# Se usa en el formulario para acotar las entradas y para avisar al usuario
# cuando se ingresa un valor fuera del rango que el modelo conoce.
EJERCICIOS = {
    "dolar": {
        "titulo": "Prediccion del precio del dolar",
        "descripcion": "Regresion lineal multiple. Devuelve el precio del dolar "
                       "a partir del dia, la inflacion y la tasa de interes.",
        "archivo": "dolar_limpio.csv",
        "modelo": "modelo_dolar.joblib",
        "unidad": "USD",
        "decimales": 2,
        "variable_dependiente": "precio_dolar",
        "variables": [
            {
                "nombre": "dia",
                "etiqueta": "Dia (numero de dia desde el inicio de la serie)",
                "min": 1,
                "max": 500,
                "paso": 1,
                "valor": 300,
                "help": "Va de 1 a 500. Afuera de ese rango el modelo "
                        "estaria extrapolando y la prediccion pierde validez.",
            },
            {
                "nombre": "inflacion",
                "etiqueta": "Inflacion (%)",
                "min": 0.01,
                "max": 0.03,
                "paso": 0.01,
                "valor": 0.02,
                "help": "En este dataset la inflacion esta entre 0.01 y 0.03 "
                        "porcentaje, que es un rango muy estrecho.",
            },
            {
                "nombre": "tasa_interes",
                "etiqueta": "Tasa de interes (%)",
                "min": 3.74,
                "max": 6.27,
                "paso": 0.01,
                "valor": 5.0,
                "help": "Entre 3.74 y 6.27 por ciento en los datos de entrenamiento.",
            },
        ],
    },
    "glucosa": {
        "titulo": "Prediccion del nivel de glucosa",
        "descripcion": "Regresion lineal multiple. Devuelve el nivel de glucosa "
                       "en mg/dL a partir de la edad, el IMC y la actividad fisica.",
        "archivo": "glucosa_limpio.csv",
        "modelo": "modelo_glucosa.joblib",
        "unidad": "mg/dL",
        "decimales": 2,
        "variable_dependiente": "nivel_glucosa",
        "variables": [
            {
                "nombre": "edad",
                "etiqueta": "Edad (años)",
                "min": 20,
                "max": 79,
                "paso": 1,
                "valor": 45,
                "help": "Edades presentes en el dataset: 20 a 79 años.",
            },
            {
                "nombre": "imc",
                "etiqueta": "IMC (indice de masa corporal)",
                "min": 14.4,
                "max": 35.58,
                "paso": 0.1,
                "valor": 25.7,
                "help": "Valores fisiologicos razonables: 14.4 a 35.58.",
            },
            {
                "nombre": "actividad_fisica",
                "etiqueta": "Actividad fisica (horas por semana)",
                "min": 0,
                "max": 9,
                "paso": 1,
                "valor": 3,
                "help": "Horas de ejercicio semanales, de 0 a 9 en el dataset.",
            },
        ],
    },
    "energia": {
        "titulo": "Prediccion del consumo de energia",
        "descripcion": "Regresion lineal multiple. Devuelve el consumo de energia "
                       "en kWh a partir de la temperatura, la hora y el dia de la semana.",
        "archivo": "energia_limpio.csv",
        "modelo": "modelo_energia.joblib",
        "unidad": "kWh",
        "decimales": 2,
        "variable_dependiente": "consumo_energia",
        "variables": [
            {
                "nombre": "temperatura",
                "etiqueta": "Temperatura (grados Celsius)",
                "min": 11.72,
                "max": 38.0,
                "paso": 0.1,
                "valor": 22.0,
                "help": "Temperaturas del dataset: 11.72 a 38 grados.",
            },
            {
                "nombre": "hora",
                "etiqueta": "Hora del dia (1 a 24)",
                "min": 1,
                "max": 24,
                "paso": 1,
                "valor": 18,
                "help": "La hora 24 equivale a la medianoche. Ojo: es una variable "
                        "ciclica, la hora 23 esta mas cerca de la 1 que de las 12, "
                        "y el modelo lineal la trata como si fuera creciente.",
            },
            {
                "nombre": "dia_semana",
                "etiqueta": "Dia de la semana (1 = lunes, 7 = domingo)",
                "min": 1,
                "max": 7,
                "paso": 1,
                "valor": 6,
                "help": "El coeficiente sale negativo porque el fin de semana hay "
                        "mas calor y menos actividad en la oficina.",
            },
        ],
    },
}

_NOMBRES_DIAS = {
    1: "Lunes", 2: "Martes", 3: "Miercoles", 4: "Jueves",
    5: "Viernes", 6: "Sabado", 7: "Domingo",
}

_cache = {"estadisticas": {}}


def cargar_modelo(clave):
    """Carga el modelo entrenado desde su archivo .joblib.

    Se cachea para no leer el disco en cada peticion, pero la primera vez
    que se llama es cuando realmente lee el archivo exportado.
    """
    if clave not in _cache:
        ruta = os.path.join(DIR_MODELOS, EJERCICIOS[clave]["modelo"])
        if not os.path.exists(ruta):
            raise FileNotFoundError(
                "No se encontro el modelo exportado en: %s. "
                "Ejecuta primero el script modelo_<%s>.py para generarlo." % (ruta, clave)
            )
        _cache[clave] = joblib.load(ruta)
    return _cache[clave]


def estadisticas(clave):
    """Devuelve minimo, maximo y media de la variable dependiente.

    El resultado se cachea por ejercicio, porque leer el CSV en cada peticion
    seria innecesario: los datos no cambian mientras el servidor este arriba.
    """
    if clave not in _cache["estadisticas"]:
        datos = pd.read_csv(os.path.join(DIR_DATOS, EJERCICIOS[clave]["archivo"]))
        objetivo = EJERCICIOS[clave]["variable_dependiente"]
        _cache["estadisticas"][clave] = {
            "min": float(datos[objetivo].min()),
            "max": float(datos[objetivo].max()),
            "media": float(datos[objetivo].mean()),
        }
    return _cache["estadisticas"][clave]


def predecir(clave, valores):
    """Ejecuta la prediccion.

    Recibe el diccionario de valores ya validado y devuelve un diccionario
    con la prediccion, la ecuacion aplicada y los avisos de valores fuera de rango.
    """
    modelo = cargar_modelo(clave)
    config = EJERCICIOS[clave]
    nombres = [v["nombre"] for v in config["variables"]]

    entrada = pd.DataFrame([[valores[n] for n in nombres]], columns=nombres)
    prediccion = float(modelo.predict(entrada)[0])

    avisos = []
    for variable in config["variables"]:
        valor = valores[variable["nombre"]]
        if valor < variable["min"] or valor > variable["max"]:
            avisos.append(
                "%s = %g esta fuera del rango de entrenamiento (%g a %g). "
                "El modelo esta extrapolando y la prediccion puede ser poco fiable."
                % (
                    variable["nombre"],
                    valor,
                    variable["min"],
                    variable["max"],
                )
            )

    ecuacion = " + ".join(
        "%+.4f * %s" % (c, n) for c, n in zip(modelo.coef_, nombres)
    ) + " %+.4f" % modelo.intercept_

    resumen = ", ".join(
        "%s = %g" % (n, valores[n]) for n in nombres
    )

    return {
        "prediccion": prediccion,
        "texto": ("%%.%df" % config["decimales"]) % prediccion,
        "unidad": config["unidad"],
        "decimales": config["decimales"],
        "ecuacion": ecuacion,
        "resumen": resumen,
        "avisos": avisos,
        "variable_dependiente": config["variable_dependiente"],
    }


def nombre_dia(numero):
    return _NOMBRES_DIAS.get(int(numero), "Dia %d" % int(numero))
