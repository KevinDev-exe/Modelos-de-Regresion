import os
import unicodedata

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

import config


def normalizar_texto(texto):
    texto = str(texto).strip().lower()
    texto = unicodedata.normalize("NFKD", texto)
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = "".join(c if (c.isalnum() or c == "_") else " " for c in texto)
    return "_".join(texto.split())


def _configurar_java():
    ruta_java = os.environ.get("JAVA_HOME")
    if not ruta_java or not os.path.isdir(ruta_java):
        for candidato in (
            r"C:\Program Files\Eclipse Adoptium\jdk-17.0.18.8-hotspot",
            r"C:\Program Files\Java\jdk-17",
        ):
            if os.path.isdir(candidato):
                os.environ["JAVA_HOME"] = candidato
                break

    spark_home = os.environ.get("SPARK_HOME")
    if spark_home and not os.path.isdir(spark_home):
        import pyspark

        os.environ["SPARK_HOME"] = os.path.dirname(pyspark.__file__)


def crear_spark():
    _configurar_java()
    spark = (
        SparkSession.builder
        .appName("ETL_Limpieza_MineriaDatos")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", config.SHUFFLE_PARTITIONS)
        .config("spark.sql.codegen.wholeStage", "false")
        .config("spark.sql.session.timeZone", "America/Bogota")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def banner(titulo):
    print("\n" + "=" * 70)
    print(titulo)
    print("=" * 70)


def ruta_sucia(archivo):
    return config.DIR_SUCIA + "\\" + archivo


def perfilar(df, etiqueta):
    banner("PERFILADO " + etiqueta)
    print("Numero de filas :", df.count())
    print("Numero de columnas:", len(df.columns))
    print("Esquema:")
    df.printSchema()

    nulos = {}
    for c in df.columns:
        n = df.filter(F.col(c).isNull()).count()
        if n:
            nulos[c] = n
    print("Nulos por columna:", nulos if nulos else "sin nulos")
    return {"filas": df.count(), "nulos": nulos, "columnas": df.columns}


def extraer(spark):
    banner("PASO 1: EXTRACCION DE LOS 3 DATASETS CRUDOS")

    if not config.DIR_SUCIA.endswith("DataSucia"):
        raise FileNotFoundError("No se encontro la carpeta DataSucia: " + config.DIR_SUCIA)

    datasets = {}
    for cfg in config.DATASETS:
        ruta = ruta_sucia(cfg["archivo"])
        df = (
            spark.read.option("header", True)
            .option("inferSchema", False)
            .option("delimiter", ",")
            .option("encoding", "UTF-8")
            .csv(ruta)
        )
        print("\n[OK] " + cfg["archivo"] + " -> " + str(df.count()) + " filas")
        perfilar(df, "CRUDO " + cfg["nombre"].upper())
        datasets[cfg["nombre"]] = df

    return datasets


if __name__ == "__main__":
    sp = crear_spark()
    extraer(sp)
    sp.stop()
