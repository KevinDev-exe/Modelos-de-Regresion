from pyspark.sql import functions as F

import config
from extract import banner, normalizar_texto


def _numerico(nombre):
    expr = F.trim(F.col(nombre).cast("string"))
    expr = F.when(expr == "", F.lit(None)).otherwise(expr)
    expr = F.regexp_replace(expr, F.lit(r"[^0-9.,\-]"), F.lit(""))
    expr = F.when(expr == "", F.lit(None)).otherwise(expr)

    expr = F.when(
        F.regexp_count(expr, F.lit(r"\.")) > 1,
        F.regexp_replace(expr, F.lit(r"\."), F.lit("")),
    ).otherwise(expr)

    expr = F.when(
        F.regexp_count(expr, F.lit(r",")) > 0,
        F.when(
            F.regexp_count(expr, F.lit(r"\.")) > 0,
            F.regexp_replace(expr, F.lit(","), F.lit("")),
        ).otherwise(F.regexp_replace(expr, F.lit(","), F.lit("."))),
    ).otherwise(expr)

    return F.round(expr.cast("double"), 10)


def normalizar_encabezados(df, cfg):
    df = df.toDF(*[normalizar_texto(c) for c in df.columns])
    df = df.select([F.trim(F.col(c).cast("string")).alias(c) for c in df.columns])
    return df


def tipar_columnas(df, cfg):
    requeridos = cfg["requeridos"]
    for c in cfg["enteros"]:
        df = df.withColumn(c, F.col(c).cast("int"))
    for c in requeridos:
        if c not in df.columns or c in cfg["enteros"]:
            continue
        df = df.withColumn(c, _numerico(c))
    return df


def eliminar_duplicados(df, cfg, registro):
    antes = df.count()
    df = df.dropDuplicates()
    exactos = antes - df.count()
    clave = cfg["clave"]
    if clave:
        df = df.dropDuplicates(subset=clave)
    por_clave = antes - df.count() - exactos
    registro["duplicados_exactos"] = exactos
    registro["duplicados_clave"] = por_clave
    return df


def eliminar_nulos(df, cfg, registro):
    requeridos = cfg["requeridos"]
    antes = df.count()
    df = df.na.drop(subset=requeridos)
    registro["nulos_eliminados"] = antes - df.count()
    return df


def validar_dominio(df, cfg, registro):
    antes = df.count()
    detalle = {}
    for c, (minimo, maximo) in cfg["rangos"].items():
        if c not in df.columns:
            continue
        previos = df.count()
        df = df.filter(F.col(c).isNotNull() & F.col(c).between(minimo, maximo))
        eliminados = previos - df.count()
        if eliminados:
            detalle[c] = eliminados
    registro["fuera_de_rango"] = antes - df.count()
    registro["fuera_de_rango_detalle"] = detalle
    return df


def _limites_iqr(df, columna, factor):
    valores = [v for v in df.stat.approxQuantile(columna, [0.25, 0.75], 0.01) if v is not None]
    if len(valores) < 2:
        return None, None
    q1, q3 = valores
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def tratar_outliers(df, cfg, registro):
    registro["outliers"] = {}
    if config.ESTRATEGIA_OUTLIERS == "conservar":
        return df

    for c in cfg["outliers"]:
        if c not in df.columns:
            continue
        inferior, superior = _limites_iqr(df, c, config.MULTIPLICADOR_IQR)
        if inferior is None:
            continue
        if config.ESTRATEGIA_OUTLIERS == "winsorize":
            outliers = df.filter((F.col(c) < inferior) | (F.col(c) > superior)).count()
            df = df.withColumn(
                c, F.round(F.least(F.greatest(F.col(c), F.lit(inferior)), F.lit(superior)), 10)
            )
            df = df.withColumn(c, _numerico(c))
            registro["outliers"][c] = {
                "estrategia": "winsorize",
                "filas_afectadas": outliers,
                "limite_inferior": round(inferior, 6),
                "limite_superior": round(superior, 6),
            }
        else:
            previos = df.count()
            df = df.filter(F.col(c).between(inferior, superior))
            registro["outliers"][c] = {
                "estrategia": "eliminar",
                "filas_afectadas": previos - df.count(),
                "limite_inferior": round(inferior, 6),
                "limite_superior": round(superior, 6),
            }
    return df


def formatear_columnas(df, cfg):
    for c, d in cfg["decimales"].items():
        if c in df.columns:
            df = df.withColumn(c, F.round(F.col(c), d))
    orden = [c for c in cfg["orden"] if c in df.columns]
    resto = [c for c in df.columns if c not in orden]
    return df.select(orden + resto)


def limpiar(df, cfg):
    banner("PASO 2: TRANSFORMACION / LIMPIEZA - " + cfg["titulo"])

    registro = {"dataset": cfg["nombre"], "filas_iniciales": df.count()}

    df = normalizar_encabezados(df, cfg)
    print("[OK] Encabezados normalizados a snake_case:", df.columns)

    df = tipar_columnas(df, cfg)
    print("[OK] Tipos de datos asignados")

    df = eliminar_duplicados(df, cfg, registro)
    df = eliminar_nulos(df, cfg, registro)
    df = validar_dominio(df, cfg, registro)
    df = tratar_outliers(df, cfg, registro)

    if df.count() == 0:
        raise ValueError(
            "La limpieza dejo el dataset '" + cfg["nombre"] + "' sin filas. "
            "Revisar los rangos de dominio definidos en config.py"
        )

    df = formatear_columnas(df, cfg)
    df.cache().count()

    registro["filas_finales"] = df.count()
    registro["columnas_finales"] = df.columns
    registro["filas_eliminadas"] = registro["filas_iniciales"] - registro["filas_finales"]

    return df, registro


def mostrar_resumen_registro(registro):
    print("\n--- Resumen de limpieza [" + registro["dataset"] + "] ---")
    print("  Filas iniciales        :", registro["filas_iniciales"])
    print("  Duplicados exactos     :", registro.get("duplicados_exactos", 0))
    print("  Duplicados por clave   :", registro.get("duplicados_clave", 0))
    print("  Filas con nulos        :", registro.get("nulos_eliminados", 0))
    print("  Filas fuera de rango   :", registro.get("fuera_de_rango", 0))
    if registro.get("fuera_de_rango_detalle"):
        print("    detalle              :", registro["fuera_de_rango_detalle"])
    for c, info in registro.get("outliers", {}).items():
        print("  Outliers [" + c + "] -> " + info["estrategia"]
              + ", filas afectadas: " + str(info["filas_afectadas"])
              + ", limites: [" + str(info["limite_inferior"]) + ", " + str(info["limite_superior"]) + "]")
    print("  Filas finales          :", registro["filas_finales"])
    print("  Columnas finales       :", registro["columnas_finales"])
