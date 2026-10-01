import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from extract import crear_spark, extraer, banner
from transform import limpiar, mostrar_resumen_registro
from load import cargar, escribir_reporte


def main():
    banner("LABORATORIO DE MINERIA DE DATOS - PROCESO ETL (EXTRACT, TRANSFORM, LOAD)")
    print("Origen  (DataSucia)  :", config.DIR_SUCIA)
    print("Destino (DataLimpia) :", config.DIR_LIMPIA)

    spark = crear_spark()
    os.makedirs(config.DIR_LIMPIA, exist_ok=True)

    try:
        datasets_crudos = extraer(spark)

        registros = []
        for cfg in config.DATASETS:
            df_limpio, registro = limpiar(datasets_crudos[cfg["nombre"]], cfg)
            mostrar_resumen_registro(registro)
            registros.append(cargar(df_limpio, cfg, registro))
            df_limpio.unpersist()

        escribir_reporte(registros)

        banner("RESUMEN GENERAL DEL PROCESO ETL")
        print("{:<10}{:<14}{:<14}{:<16}".format("Dataset", "Filas sucias", "Filas limpias", "Archivo"))
        for r in registros:
            print("{:<10}{:<14}{:<14}{:<16}".format(
                r["dataset"], r["filas_iniciales"], r["filas_finales"],
                os.path.basename(r["ruta_salida"])))

        banner("PROCESO ETL FINALIZADO CON EXITO")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
