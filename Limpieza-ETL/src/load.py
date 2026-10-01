import os

from pyspark.sql import functions as F

import config
from extract import banner


def escribir_csv(df, ruta_destino):
    # En Windows Spark requiere winutils.exe para escribir con su writer de
    # Hadoop, por eso se materializa el DataFrame con toPandas() y se escribe
    # el CSV con pandas (mismo esquema de trabajo del taller del primer semestre).
    os.makedirs(os.path.dirname(ruta_destino), exist_ok=True)
    df.toPandas().to_csv(ruta_destino, index=False, encoding="utf-8")
    return ruta_destino


def verificar_calidad(df, cfg):
    problemas = []

    for c in cfg["requeridos"]:
        nulos = df.filter(F.col(c).isNull()).count()
        if nulos:
            problemas.append("nulos en columna requerida '" + c + "': " + str(nulos))

    for c in cfg["rangos"]:
        if c not in df.columns:
            problemas.append("columna esperada ausente: " + c)
            continue
        minimo, maximo = cfg["rangos"][c]
        fuera = df.filter(~F.col(c).between(minimo, maximo)).count()
        if fuera:
            problemas.append("valores fuera de rango en '" + c + "': " + str(fuera))

    duplicados = df.count() - df.dropDuplicates().count()
    if duplicados:
        problemas.append("filas duplicadas: " + str(duplicados))

    vacias = [c for c in df.columns if df.filter(F.col(c).isNull()).count() > 0]
    return problemas, vacias


def cargar(df, cfg, registro):
    banner("PASO 3: CARGA DE DATOS LIMPIOS - " + cfg["titulo"])

    problemas, vacias = verificar_calidad(df, cfg)
    registro["validacion"] = problemas if problemas else "OK - sin inconsistencias"
    registro["columnas_con_nulos"] = vacias

    if problemas:
        print("[X] Se detectaron problemas de calidad:")
        for p in problemas:
            print("    - " + p)
        raise ValueError("La validacion de calidad fallo para " + cfg["nombre"])

    print("[OK] Validacion de calidad superada")
    if vacias:
        print("[OK] Columnas con nulos residuales:", vacias)
    else:
        print("[OK] Ninguna columna presenta nulos")

    os.makedirs(config.DIR_LIMPIA, exist_ok=True)
    ruta = os.path.join(config.DIR_LIMPIA, cfg["salida"])
    escribir_csv(df, ruta)
    registro["ruta_salida"] = ruta

    print("[OK] Guardado en DataLimpia:", ruta)
    print("[OK] Filas escritas:", df.count())
    df.show(5, truncate=False)
    return registro


def escribir_reporte(registros):
    lineas = []
    lineas.append("REPORTE DE CALIDAD - PROCESO ETL (LIMPIEZA DE DATOS)")
    lineas.append("=" * 70)
    lineas.append("Estrategia de outliers: " + config.ESTRATEGIA_OUTLIERS
                  + " (factor IQR = " + str(config.MULTIPLICADOR_IQR) + ")")
    lineas.append("Origen  : " + config.DIR_SUCIA)
    lineas.append("Destino : " + config.DIR_LIMPIA)
    lineas.append("")

    for r in registros:
        lineas.append("-" * 70)
        lineas.append("DATASET: " + r["dataset"].upper())
        lineas.append("-" * 70)
        lineas.append("  Filas iniciales       : " + str(r["filas_iniciales"]))
        lineas.append("  Duplicados exactos    : " + str(r.get("duplicados_exactos", 0)))
        lineas.append("  Duplicados por clave  : " + str(r.get("duplicados_clave", 0)))
        lineas.append("  Filas con nulos       : " + str(r.get("nulos_eliminados", 0)))
        lineas.append("  Filas fuera de rango  : " + str(r.get("fuera_de_rango", 0)))
        detalle = r.get("fuera_de_rango_detalle") or {}
        for c, n in detalle.items():
            lineas.append("      - " + c + ": " + str(n) + " eliminadas")
        for c, info in (r.get("outliers") or {}).items():
            lineas.append("  Outliers " + c + " ("
                          + info["estrategia"] + "): " + str(info["filas_afectadas"]) + " valores")
            lineas.append("      limites: ["
                          + str(info["limite_inferior"]) + ", " + str(info["limite_superior"]) + "]")
        lineas.append("  Filas finales         : " + str(r["filas_finales"]))
        lineas.append("  Columnas finales      : " + ", ".join(r["columnas_finales"]))
        lineas.append("  Columnas con nulos    : "
                      + (", ".join(r["columnas_con_nulos"]) if r["columnas_con_nulos"] else "ninguna"))
        lineas.append("  Validacion            : " + str(r["validacion"]))
        lineas.append("  Archivo generado      : " + r["ruta_salida"])
        lineas.append("")

    contenido = "\n".join(lineas)
    with open(config.REPORTE_CALIDAD, "w", encoding="utf-8") as f:
        f.write(contenido)
    print("\n[OK] Reporte de calidad guardado en:", config.REPORTE_CALIDAD)
    return contenido
