# Limpieza ETL - Laboratorio de Mineria de Datos

Proceso ETL (Extract, Transform, Load) hecho con **PySpark** para limpiar los 3
datasets crudos y dejarlos listos para la fase de modelado (regresion lineal multiple).

## Estructura

```
Limpieza-ETL/
├── src/
│   ├── config.py      Rutas y reglas de limpieza de cada dataset
│   ├── extract.py     Paso 1: lectura de los CSV + perfilado crudo
│   ├── transform.py   Paso 2: limpieza de los datos
│   ├── load.py        Paso 3: validacion, escritura en DataLimpia y reporte
│   └── main.py        Orquestador del proceso completo
└── reporte_calidad_etl.txt   (se genera al ejecutar)
```

## Como ejecutar

```bash
cd Limpieza-ETL/src
python main.py
```

Resultados:

```
Dataset   Filas sucias  Filas limpias  Archivo
dolar     500           500            dolar_limpio.csv
energia   10000         10000          energia_limpio.csv
glucosa   2000          2000           glucosa_limpio.csv
```

Los CSV limpios quedan en `DataLimpia/` y el detalle de lo que se limpio queda en
`reporte_calidad_etl.txt`.

## Que hace la limpieza

| Paso | Descripcion |
|------|-------------|
| Normalizacion de nombres | `Precio_Dolar` -> `precio_dolar`, sin tildes ni mayusculas |
| Tipos de datos | Todo se lee como texto y se castea a `int` o `double` |
| Conversion numerica | Limpia simbolos, resuelve coma/punto decimal y separador de miles |
| Duplicados | Exactos y por clave de negocio |
| Nulos | Se eliminan las filas incompletas en variables requeridas |
| Rango de dominio | Descarta valores imposibles (hora 1-24, dia_semana 1-7, IMC, precio, etc.) |
| Outliers | Metodo IQR (factor 1.5) con estrategia *winsorize* (recorta en vez de borrar) |

Los CSV limpios conservan las mismas columnas que los crudos, unicamente con los
nombres normalizados a `snake_case`.

## Configuracion

En `config.py` se puede cambiar el comportamiento sin tocar el resto del codigo:

```python
MULTIPLICADOR_IQR = 1.5
ESTRATEGIA_OUTLIERS = "winsorize"   # "winsorize" | "eliminar" | "conservar"
```

Ademas, en `DATASETS` estan los rangos validos (`rangos`), las columnas a las que se
les aplica IQR (`outliers`) y los decimales de salida (`decimales`).

## Notas del entorno

- Requiere **Java 17+** y `pyspark` instalado.
- En Windows Spark necesita `winutils.exe` para escribir con su writer de Hadoop.
  Como no esta instalado en este equipo, `load.py` materializa el DataFrame con
  `toPandas()` y escribe el CSV con pandas. Todo el procesamiento de limpieza se
  hace igual con PySpark.
- `extract.py` corrige automaticamente un `SPARK_HOME` mal configurado apuntando a
  una ruta inexistente.
