"""Graficas generadas bajo demanda a partir de los datos que ingresa el usuario.

No se leen imagenes del disco: cada figura se construye en memoria con los
datos limpios del ejercicio y el punto que el usuario digito, y se devuelve
como imagen embebida en el HTML.

Se usa el backend Agg de matplotlib porque en un servidor web no hay pantalla
donde dibujar. Ademas se reproducen los mismos datos de prueba que usan los
scripts de ModeladoIA (test_size=0.2, random_state=42) para que las graficas
correspondan a la evaluacion real del modelo y no al ajuste sobre los datos
de entrenamiento.
"""

import base64
import io
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import modelos

# Paleta sobria, coherente con la interfaz.
AZUL = "#1b3a57"
NARANJA = "#e07a3f"
VERDE = "#2f855a"
GRIS = "#9aa5b1"

TAMANO_TEST = 0.2
SEMILLA = 42


def _a_base64(figura):
    """Convierte una figura de matplotlib en un string base64 para el HTML."""
    buffer = io.BytesIO()
    figura.savefig(buffer, format="png", dpi=110, bbox_inches="tight", facecolor="white")
    buffer.seek(0)
    codigo = base64.b64encode(buffer.read()).decode("ascii")
    plt.close(figura)
    return "data:image/png;base64," + codigo


def _datos_y_test(clave):
    """Carga los datos limpios y devuelve la particion de prueba del ejercicio."""
    config = modelos.EJERCICIOS[clave]
    datos = pd.read_csv(os.path.join(modelos.DIR_DATOS, config["archivo"]))

    nombres = [v["nombre"] for v in config["variables"]]
    objetivo = config["variable_dependiente"]

    X = datos[nombres]
    y = datos[objetivo]

    _, X_test, _, y_test = modelos.train_test_split(
        X, y, test_size=TAMANO_TEST, random_state=SEMILLA
    )

    return datos, X_test, y_test, objetivo, nombres


def grafica_real_vs_predicho(clave, valores):
    """Dispersion de valores reales contra predichos, con la prediccion del usuario.

    Sirve para ver visualmente que tan bien ajusta el modelo: los puntos cerca
    de la diagonal indican buena prediccion.
    """
    modelo = modelos.cargar_modelo(clave)
    datos, X_test, y_test, objetivo, nombres = _datos_y_test(clave)

    entrada = pd.DataFrame([[valores[n] for n in nombres]], columns=nombres)
    pred_usuario = float(modelo.predict(entrada)[0])

    y_pred_test = modelo.predict(X_test)

    figura, eje = plt.subplots(figsize=(7.2, 6))

    eje.scatter(y_test, y_pred_test, s=14, alpha=0.35, color=AZUL, label="Datos de prueba")
    limite = float(max(y_test.max(), y_pred_test.max())) * 1.02
    eje.plot([0, limite], [0, limite], "--", color=GRIS, linewidth=1.5,
             label="Ajuste perfecto")
    eje.scatter([pred_usuario], [pred_usuario], s=150, marker="*", color=NARANJA,
                zorder=5, label="Su prediccion")
    eje.annotate(
        "  %.2f" % pred_usuario,
        (pred_usuario, pred_usuario),
        color=NARANJA, fontweight="bold", fontsize=10,
    )

    eje.set_xlabel("Valor real de %s" % objetivo)
    eje.set_ylabel("Valor predicho")
    eje.set_title("Valor real vs valor predicho")
    eje.set_xlim(0, limite)
    eje.set_ylim(0, limite)
    eje.legend(loc="upper left", fontsize=9)
    eje.grid(True, alpha=0.3)

    return {
        "titulo": "Ajuste del modelo",
        "descripcion": "Cada punto es un dato de prueba. La distancia a la diagonal "
                       "es el error de la predaccion; su estrella marca donde cae su caso.",
        "imagen": _a_base64(figura),
    }


def grafica_por_variable(clave, valores, variable):
    """Relacion entre una variable independiente y la variable dependiente.

    Incluye la recta de regresion ajustada sobre todos los datos y el punto
    que el usuario digito, para que vea donde se ubica su caso en la nube.
    """
    config = modelos.EJERCICIOS[clave]
    modelo = modelos.cargar_modelo(clave)
    datos, _, _, objetivo, _ = _datos_y_test(clave)

    nombre = variable["nombre"]
    x = datos[nombre].to_numpy(dtype=float)
    y = datos[objetivo].to_numpy(dtype=float)
    x_usuario = float(valores[nombre])
    y_usuario = float(modelo.predict(
        pd.DataFrame([[valores[n] for n in [v["nombre"] for v in config["variables"]]]],
                     columns=[v["nombre"] for v in config["variables"]])
    )[0])

    # Recta de regresion simple de esa variable contra el objetivo, calculada
    # con los mismos datos para mostrar la tendencia que el modelo captura.
    pendiente, intercepto = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 100)

    figura, eje = plt.subplots(figsize=(7.2, 5.2))

    # Para variables de pocas categorias se usa un grafico de cajas; para
    # variables continuas, dispersion.
    unicos = np.unique(x)
    if len(unicos) <= 26:
        caja = plt.boxplot(
            [y[x == valor] for valor in unicos],
            positions=range(len(unicos)),
            widths=0.6,
            patch_artist=True,
            showfliers=False,
        )
        for caja_art in caja["boxes"]:
            caja_art.set_facecolor("#dbe4ee")
            caja_art.set_edgecolor(AZUL)
        for elemento in caja["whiskers"] + caja["caps"]:
            elemento.set_color(AZUL)
        for elemento in caja["medians"]:
            elemento.set_color(NARANJA)
            elemento.set_linewidth(2)
        eje.plot(unicos, pendiente * unicos + intercepto, color=NARANJA, linewidth=2,
                 label="Tendencia lineal")
        eje.set_xticks(range(len(unicos)))
        eje.set_xticklabels(
            [modelos.nombre_dia(v) if nombre == "dia_semana" else ("%g" % v) for v in unicos],
            rotation=0 if len(unicos) <= 8 else 45,
        )
    else:
        eje.scatter(x, y, s=8, alpha=0.2, color=AZUL, label="Todos los datos")
        eje.plot(xs, pendiente * xs + intercepto, color=NARANJA, linewidth=2,
                 label="Tendencia lineal")
        eje.set_xlabel(nombre)

    # Punto del usuario siempre visible, por encima de la nube.
    posicion = x_usuario
    if len(unicos) <= 26:
        # En el grafico de cajas el eje usa indices, no el valor real.
        cercania = np.abs(unicos - x_usuario)
        indice = int(np.argmin(cercania))
        posicion = indice
        desplazamiento = 0.45
    else:
        desplazamiento = (y.max() - y.min()) * 0.06

    eje.scatter([posicion], [y_usuario], s=170, marker="*", color="#c53030",
                zorder=6, label="Su caso")
    limite_y = y.max() - y.min()
    eje.annotate(
        "  %.2f %s" % (y_usuario, config["unidad"]),
        (posicion, y_usuario),
        va="center", color="#c53030", fontweight="bold", fontsize=9,
    )
    eje.set_ylim(max(0, y.min() - limite_y * 0.15),
                 y.max() + limite_y * 0.15)

    eje.set_ylabel(objetivo)
    eje.set_title("%s vs %s" % (nombre, objetivo))
    eje.legend(loc="upper left", fontsize=9)
    eje.grid(True, alpha=0.3, axis="y")

    if len(unicos) > 26:
        eje.set_xlabel(nombre)

    return {
        "titulo": "Influencia de %s" % nombre,
        "descripcion": "Como se comporta %s cuando las demas variables se "
                       "consideran constantes. La estrella es su caso." % nombre,
        "imagen": _a_base64(figura),
    }


def grafica_distribucion_prediccion(clave, valores):
    """Distribucion de la variable dependiente y donde cae la prediccion.

    Responde a la pregunta util: el valor prediceo es tipico, alto o bajo
    dentro de lo que se observa en los datos.
    """
    config = modelos.EJERCICIOS[clave]
    modelo = modelos.cargar_modelo(clave)
    datos, _, _, objetivo, nombres = _datos_y_test(clave)

    y = datos[objetivo].to_numpy(dtype=float)
    y_usuario = float(modelo.predict(
        pd.DataFrame([[valores[n] for n in nombres]], columns=nombres)
    )[0])

    figura, eje = plt.subplots(figsize=(7.2, 4.8))

    eje.hist(y, bins=40, color="#dbe4ee", edgecolor=AZUL, linewidth=0.5,
             label="Datos observados")
    eje.axvline(y_usuario, color="#c53030", linewidth=2.5, label="Su prediccion")
    eje.axvline(y.mean(), color=VERDE, linewidth=2, linestyle="--", label="Media de los datos")

    percentil = float((y < y_usuario).mean() * 100)
    eje.set_xlabel("%s (%s)" % (objetivo, config["unidad"]))
    eje.set_ylabel("Frecuencia")
    eje.set_title("Donde cae su prediccion dentro de la distribucion")
    eje.legend(fontsize=9)
    eje.grid(True, alpha=0.3, axis="y")

    # Franja que ubica visualmente la prediccion entre el minimo y el maximo.
    eje.set_xlim(y.min() - (y.max() - y.min()) * 0.05,
                 y.max() + (y.max() - y.min()) * 0.05)

    return {
        "titulo": "Posicion de la prediccion",
        "descripcion": "Su prediccion queda en el percentil %.0f de los datos "
                       "(minimo %.2f, maximo %.2f, media %.2f %s)."
                       % (percentil, y.min(), y.max(), y.mean(), config["unidad"]),
        "imagen": _a_base64(figura),
    }


def graficas_ejercicio(clave, valores):
    """Devuelve todas las graficas del ejercicio segun los datos ingresados."""
    config = modelos.EJERCICIOS[clave]
    lista = [grafica_real_vs_predicho(clave, valores)]

    for variable in config["variables"]:
        lista.append(grafica_por_variable(clave, valores, variable))

    lista.append(grafica_distribucion_prediccion(clave, valores))

    return lista
