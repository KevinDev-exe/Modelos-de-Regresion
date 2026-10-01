"""Interfaz web de prediccion para los tres ejercicios de regresion lineal.

Uso:
    python app.py

Despues abrir en el navegador: http://127.0.0.1:5000

La aplicacion no reentrena nada. Solo carga los archivos .joblib que
exportaron los scripts de ModeladoIA y los usa para predecir.
"""

import os
import sys

from flask import Flask, render_template, request

import modelos
import graficas

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

app = Flask(__name__)

RUTA_INDEX = "index.html"


def valores_por_defecto(clave):
    return {v["nombre"]: v["valor"] for v in modelos.EJERCICIOS[clave]["variables"]}


def claves_validas():
    return list(modelos.EJERCICIOS.keys())


@app.route("/", methods=["GET", "POST"])
def index():
    clave = request.form.get("ejercicio") or request.args.get("ejercicio") or "dolar"

    if clave not in modelos.EJERCICIOS:
        clave = "dolar"

    config = modelos.EJERCICIOS[clave]
    errores = {}
    avisos = []
    resultado = None

    if request.method == "POST":
        leidos = {}
        for variable in config["variables"]:
            nombre = variable["nombre"]
            bruto = request.form.get(nombre, "").strip()
            if bruto == "":
                errores[nombre] = "Este campo es obligatorio."
                continue
            try:
                leidos[nombre] = float(bruto)
            except ValueError:
                errores[nombre] = "Debe ser un valor numerico, no %r." % bruto

        if not errores:
            # La prediccion se calcula siempre. Si un valor cae fuera del rango
            # de entrenamiento no se bloquea, solo se avisa, porque asi se puede
            # ver cuanto cambia el resultado al salirse de lo que el modelo conoce.
            resultado = modelos.predecir(clave, leidos)
            avisos = resultado["avisos"]
        else:
            leidos = {**valores_por_defecto(clave), **leidos}
    else:
        leidos = valores_por_defecto(clave)

    figuras = []
    if resultado:
        try:
            figuras = graficas.graficas_ejercicio(clave, leidos)
        except Exception as error:  # una falla grafica no debe tumbar la pagina
            print("No se pudieron generar las graficas:", error)

    contexto = {
        "titulo": config["titulo"],
        "descripcion": config["descripcion"],
        "ejercicios": modelos.EJERCICIOS,
        "clave": clave,
        "actual": clave,
        "config": config,
        "valores": leidos,
        "errores": errores,
        "avisos": avisos,
        "resultado": resultado,
        "estadisticas": modelos.estadisticas(clave),
        "nombre_dia": modelos.nombre_dia,
        "graficas": figuras,
    }
    return render_template(RUTA_INDEX, **contexto)


@app.errorhandler(500)
def error_500(error):
    return render_template(
        RUTA_INDEX,
        titulo="Error",
        descripcion="Ocurrio un error al procesar la solicitud.",
        ejercicios={},
        clave="dolar",
        config=None,
        valores={},
        errores={"general": "Error interno. Revisa la consola donde corre el servidor."},
        avisos=[],
        resultado=None,
        estadisticas=None,
        nombre_dia=lambda n: str(n),
    ), 500


if __name__ == "__main__":
    print("=" * 60)
    print("INTERFAZ WEB - PREDICCION CON MODELOS DE REGRESION LINEAL")
    print("=" * 60)
    print("Datos:  ", modelos.DIR_DATOS)
    print("Modelos:", modelos.DIR_MODELOS)

    problemas = 0
    for clave, config in modelos.EJERCICIOS.items():
        ruta = os.path.join(modelos.DIR_MODELOS, config["modelo"])
        if os.path.exists(ruta):
            print("  [OK]    modelo %-9s -> %s" % (clave, config["modelo"]))
        else:
            print("  [FALTA] modelo %-9s -> %s" % (clave, config["modelo"]))
            problemas += 1

        ruta_csv = os.path.join(modelos.DIR_DATOS, config["archivo"])
        if not os.path.exists(ruta_csv):
            print("  [FALTA] datos  %-9s -> %s" % (clave, config["archivo"]))
            problemas += 1

    if problemas:
        print("\nFaltan %d archivo(s). Ejecuta primero los scripts de "
              "ModeladoIA para generarlos." % problemas)

    print("\nAbre en el navegador: http://127.0.0.1:5000")
    print("Para detener el servidor presiona Ctrl + C\n")

    app.run(debug=False, port=5000)
