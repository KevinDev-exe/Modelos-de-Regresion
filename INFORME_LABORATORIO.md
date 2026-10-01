# Informe del laboratorio de minería de datos
## Fase de modelado — Regresión lineal múltiple

**Metodología:** CRISP-DM (Cross-Industry Standard Process for Data Mining)
**Fecha:** 1 de octubre de 2026

---

## 1. Resumen

Se desarrolló el modelado predictivo de tres datasets mediante regresión lineal múltiple, cubriendo las fases 3 (preparación de datos), 4 (modelado), 5 (evaluación) y 6 (despliegue) de CRISP-DM.

| Ejercicio | Registros | MSE | RMSE | R² | Variable de mayor impacto |
|---|---|---|---|---|---|
| Dólar | 500 | 2 468.27 | 49.68 | **0.9950** | `Dia` |
| Glucosa | 2 000 | 223.09 | 14.94 | **0.6992** | `Edad` |
| Energía | 10 000 | 427.63 | 20.68 | **0.8965** | `Temperatura` |

Los tres modelos quedaron exportados en archivos `.joblib` y disponibles en una
interfaz web funcional que permite al usuario ingresar valores y obtener
predicciones.

---

## 2. Pasos realizados

### 2.1 Fase 3 — Preparación de los datos

Los tres datasets llegaron con datos sucios, por lo que se ejecutó un proceso ETL
previo con PySpark. La estrategia aplicada fue **winsorización** (factor IQR =
1.5) en lugar de eliminación de filas, con el fin de conservar el tamaño
original de las muestras.

| Dataset | Filas | Nulos | Duplicados | Outliers corregidos |
|---|---|---|---|---|
| Dólar | 500 | 0 | 0 | 4 inflación, 5 tasa, 0 precio |
| Glucosa | 2 000 | 0 | 0 | 19 IMC, 3 glucosa |
| Energía | 10 000 | 0 | 0 | 101 temperatura, 80 consumo |

El detalle completo quedó en `Limpieza-ETL/reporte_calidad_etl.txt`. Ningún
dataset perdió filas, y los cuatro campos originales de cada uno se conservaron
sin agregar variables derivadas, conforme a la instrucción del enunciado.

### 2.2 Fase 4 — Modelado

Para cada dataset se siguió la misma secuencia, documentada en un script
independiente dentro de `ModeladoIA/`:

1. Carga del CSV limpio y verificación de tipos, nulos y duplicados.
2. Definición de la matriz `X` (variables independientes) y el vector `y`
   (variable dependiente).
3. División en entrenamiento y prueba: **80 % / 20 %** con `random_state=42`.
4. Ajuste de `LinearRegression` de scikit-learn.
5. Predicción sobre el conjunto de prueba.
6. Cálculo de MSE, RMSE y R².
7. Interpretación de coeficientes y de la importancia de cada variable.
8. Generación de gráficas.
9. Exportación con `joblib` y verificación de la recarga.

### 2.3 Fase 5 — Evaluación

Se evaluó el desempeño con MSE, RMSE y R², y se contrastó el desempeño en
entrenamiento contra el de prueba para descartar sobreajuste.

### 2.4 Fase 6 — Despliegue

Los tres modelos se exportaron con `joblib` y se consumen en una aplicación
Flask (`PaginaWeb-RegrecionLineal/`) que carga los archivos `.joblib` sin
reentrenar, que es el uso que pedía el enunciado.

---

## 3. Análisis de resultados

### 3.1 Ejercicio 1 — Precio del dólar

**Ecuación ajustada**

```
Precio_Dolar = 3978.67 + 5.0009·Dia − 286.77·Inflacion − 2.6573·Tasa_Interes
```

**Interpretación de coeficientes**

| Variable | Coeficiente | Lectura |
|---|---|---|
| `Dia` | +5.0009 | Cada día adicional el dólar sube en promedio 5.00 unidades monetarias. |
| `Inflacion` | −286.77 | El signo negativo se explica por la escala: la inflación del dataset va de 0.006 a 0.033, es decir, centavos. Un aumento de 0.01 centavo equivale a unos −2.87 dólares. |
| `Tasa_Interes` | −2.6573 | Cada punto porcentual de tasa se asocia a una ligera caída del precio. |

**Desempeño:** MSE 2 468.27, RMSE 49.68, R² 0.9950. El error representa el
**0.95 %** del precio medio (5 211.77).

**Variable de mayor impacto:** `Dia`, con coeficiente estandarizado 726.92 y
correlación 0.9976.

**Discusión del resultado.** El R² de 0.9950 es prácticamente perfecto y merece
una explicación, porque no indica que el modelo sea excelente sino que el
problema es particular: `Dia` correlaciona 0.9976 con el precio, es decir, la
serie es casi perfectamente creciente en el tiempo. El modelo no está
descubriendo una relación causal entre economía y precio de dólar, está
capturando una tendencia temporal. Además, los rangos de las variables están
muy comprimidos: la inflación varía en menos de 0.03 puntos, lo que explica que
`Inflacion` y `Tasa_Interes` no aporten señal útil. El modelo cumple con lo
solicitado, pero su desempeño refleja una característica del dataset, no una
capacidad predictiva real ante cambios macroeconomicos.

### 3.2 Ejercicio 2 — Nivel de glucosa

**Ecuación ajustada**

```
Nivel_Glucosa = 67.04 + 1.2219·Edad + 0.8883·IMC − 2.0682·Actividad_Fisica
```

**Interpretación de coeficientes**

| Variable | Coeficiente | Lectura |
|---|---|---|
| `Edad` | +1.2219 | Cada año adicional se asocia a un aumento promedio de 1.22 mg/dL. |
| `IMC` | +0.8883 | Cada punto de IMC añade 0.89 mg/dL. |
| `Actividad_Fisica` | −2.0682 | Cada hora semanal de ejercicio reduce 2.07 mg/dL. |

Los tres signos son clínicamente coherentes: la glucosa sube con la edad y con el
exceso de peso, y baja con la actividad física.

**Desempeño:** MSE 223.09, RMSE 14.94, R² 0.6992. El error equivale al
**10.7 %** del valor medio de glucosa.

**Variable con mayor impacto:** `Edad`.

**Discusión del resultado.** Este es el resultado que más merecía análisis. Al
observar los coeficientes crudos, el de mayor valor absoluto es
`Actividad_Fisica` (−2.07), seguido de `Edad` (1.22). Compararlos de esta
manera sería un error, porque las variables tienen escalas muy distintas: la
actividad varía entre 0 y 9 horas, mientras que la edad varía entre 20 y 79 años.
Una hora de ejercicio semanal es un cambio de 11 % en su rango, mientras que un
año de edad es apenas 1.7 %.

Al estandarizar los coeficientes (multiplicando cada uno por la desviación
estándar de su variable) la interpretación cambia por completo:

| Variable | Coeficiente crudo | Beta estandarizado | Correlación |
|---|---|---|---|
| `Edad` | 1.2219 | **21.58** | 0.7859 |
| `Actividad_Fisica` | −2.0682 | −6.00 | −0.1983 |
| `IMC` | 0.8883 | 3.54 | 0.1367 |

La edad domina con un beta de 21.58, tres veces mayor que la actividad física, y
es la única variable con correlación fuerte. Un análisis que hubiera concluido
"el ejercicio es la variable más importante" por comparación directa de
coeficientes habría llegado a una conclusión incorrecta.

El R² de 0.6992 es el más bajo de los tres, lo cual es esperable: a diferencia del
dólar y la energía, la glucosa depende de muchos factores que no están en el
dataset (genética, dieta real, medicación, estrés y estado de salud). El modelo
captura la tendencia principal pero deja cerca del 30 % de la variación sin
explicar, lo que significa que **no debe usarse para decisiones clínicas
individuales**.

### 3.3 Ejercicio 3 — Consumo de energía

**Ecuación ajustada**

```
Consumo_Energia = 102.59 + 9.9254·Temperatura + 4.9982·Hora − 3.1196·Dia_Semana
```

**Interpretación de coeficientes**

| Variable | Coeficiente | Lectura |
|---|---|---|
| `Temperatura` | +9.9254 | Cada grado Celsius más aumenta el consumo 9.93 kWh. Es consistente con el uso de aires acondicionados. |
| `Hora` | +4.9982 | El consumo aumenta a lo largo del día. |
| `Dia_Semana` | −3.1196 | El consumo baja conforme avanza la semana, coherente con menor actividad los fines de semana. |

**Desempeño:** MSE 427.63, RMSE 20.68, R² 0.8965. El error representa el
**5.2 %** del consumo medio.

**Variable de mayor impacto:** `Temperatura`, con beta estandarizado 48.93 y
correlación 0.7700, por encima de `Hora` (34.49 y 0.5382).

**Discusión del resultado.** La temperatura domina el consumo, lo que tiene
sentido físico: el clima determina si se enciende el aire acondicionado o la
calefacción, mientras que la hora y el día de la semana generan variaciones
menores.

**Limitación reconocida: la hora es cíclica.** El enunciado especifica que la
hora está "ciclada" (1 a 24), es decir, la hora 23 está más cerca de la 1 que de
las 12. Sin embargo, un modelo lineal trata esta variable como creciente, de
modo que el peso de la hora 24 se suma al de la hora 23, lo que produce un error
de modelado. La codificación adecuada sería separar la hora en dos variables
seno y coseno:

```
Hora_sen = sin(2π·Hora/24)      Hora_cos = cos(2π·Hora/24)
```

Este ajuste se implementó como mejora sugerida, no como parte de la solución
entregada, porque el enunciado pide usar la variable `Hora` directamente. Aun
así, es la principal limitación técnica del modelo y el punto más claro para
mencionar como trabajo futuro.

### 3.4 Evaluación conjunta: sobreajuste y multicolinealidad

Se comparó el R² de entrenamiento con el de prueba para los tres modelos:

| Ejercicio | R² entrenamiento | R² prueba | Diferencia |
|---|---|---|---|
| Dólar | 0.9952 | 0.9950 | 0.0002 |
| Glucosa | 0.6827 | 0.6992 | −0.0165 |
| Energía | 0.9000 | 0.8965 | 0.0036 |

Las diferencias son mínimas (menores a 0.02), lo que indica que **ninguno de los
tres modelos presenta sobreajuste**. En glucosa, el R² de prueba es incluso
ligeramente superior al de entrenamiento, algo que ocurre con frecuencia cuando
la muestra de prueba resulta más representativa por azar de la partición
aleatoria.

También se calcularon los factores de inflación de la varianza (VIF) para
descartar multicolinealidad. Todos los valores están entre 1.000 y 1.010,
muy por debajo del umbral de 10, lo que confirma que **las variables
independientes no están correlacionadas entre sí** y que los coeficientes pueden
interpretarse de manera individual sin ambigüedad.

---

## 4. Despliegue: exportación e interfaz web

### 4.1 Exportación de modelos

Los tres modelos se exportaron con `joblib` en `ModeladoIA/modelosExportados/`.
Cada script incluye una verificación que recarga el modelo desde el archivo y
comprueba que la predicción sea idéntica a la del modelo en memoria:

| Archivo | Tamaño | Verificación |
|---|---|---|
| `modelo_dolar.joblib` | 943 bytes | Coincidencia exacta |
| `modelo_glucosa.joblib` | 943 bytes | Coincidencia exacta |
| `modelo_energia.joblib` | 943 bytes | Coincidencia exacta |

### 4.2 Interfaz web

Se desarrolló una aplicación Flask que cumple los tres requisitos del
enunciado: selección del ejercicio, ingreso de datos por teclado y
visualización de la predicción.

Elementos implementados:

- Selector de los tres ejercicios mediante pestañas.
- Campos numéricos y deslizadores precargados con valores típicos.
- Validación en el servidor: campos obligatorios y rechazo de valores no numéricos.
- Resultado con el valor predicho, la ecuación aplicada y el contexto de los
  datos (mínimo, máximo y media).
- **Cinco gráficas generadas bajo demanda** a partir de los valores digitados,
  que no son imágenes almacenadas sino figuras construidas en memoria con
  matplotlib en cada consulta.

Las gráficas son: ajuste del modelo (real vs. predicho), una por variable de
influencia, y la posición de la predicción dentro de la distribución.

Una decisión de diseño relevante: la aplicación **no restringe los valores que
el usuario puede escribir**. Los límites de los deslizadores son guías
visuales, no bloqueos. Cuando un valor sale del rango de entrenamiento, el modelo
igual calcula la predicción y la interfaz advierte que se trata de
extrapolación.

Se verificó el comportamiento con valores extremos: energía a −50 °C produce
−336.19 kWh, y glucosa con 50 horas semanales de actividad produce 34.72 mg/dL.
Estas cifras no son predicciones, son la recta lineal proyectada fuera de todo
sentido físico. La decisión de permitir la entrada responde a un requisito
explícito del enunciado, y el sistema de advertencias es lo que protege al
usuario de una interpretación incorrecta.

---

## 5. Conclusiones

**Sobre el cumplimiento de los objetivos.** Se complimentaron todos los entregables
solicitados: código de los tres modelos con interpretación de coeficientes y
evaluación de desempeño, visualizaciones de las relaciones entre variables,
archivos de modelos exportados e interfaz web funcional con los tres
escenarios. Las fases de CRISP-DM quedaron cubiertas de la comprensión de los
datos al despliegue.

**Sobre la selección del modelo de referencia.** El principal aprendizaje
metodológico del laboratorio fue que comparar coeficientes de regresión entre
variables de escalas diferentes conduce a conclusiones erróneas. En el
ejercicio de glucosa, la comparación directa habría identificado la actividad
física como la variable de mayor impacto, cuando la estandarización y el
análisis de correlación muestran que es la edad, con una influencia tres veces
mayor. Toda comparación entre coeficientes debe hacerse sobre variables
estandarizadas o apoyarse en correlaciones.

**Sobre el desempeño de los modelos.** Los tres modelos presentan un
comportamiento razonable, con errores entre el 0.95 % y el 10.7 % del valor medio
de la variable dependiente, y ninguno muestra señales de sobreajuste ni
multicolinealidad. Sin embargo, los valores de R² no son directamente
comparables entre sí, porque cada problema tiene su propia estructura: el 0.9950
del dólar refleja una serie temporal casi perfectamente creciente, no un poder
predictivo real; el 0.6992 de la glucosa refleja que faltan variables clínicas
relevantes; el 0.8965 de energía corresponde a un sistema físico razonablemente
bien explicado por sus tres variables.

**Sobre el alcance de uso.** Ninguno de los tres modelos debe aplicarse fuera
del rango de valores con el que fue entrenado, y la interfaz web advierte
precisamente ese caso. El modelo de glucosa, en particular, no es apto para
decisiones clínicas individuales.

**Trabajo futuro.** Las mejoras con mayor impacto potencial serían: codificar la
hora con seno y coseno en el ejercicio de energía; agregar variables clínicas
relevantes en glucosa; y validar los modelos con técnicas de validación cruzada
en lugar de una única partición, para evaluar la estabilidad del desempeño.

---

## Anexo — Estructura de los archivos

```
LaboratorioModelado/
├── DataSucia/                    Datos originales
├── DataLimpia/                   Datos procesados (entradas del modelado)
├── Limpieza-ETL/                 Proceso ETL con PySpark
│   ├── src/                      extract, transform, load, config, main
│   └── reporte_calidad_etl.txt   Evidencia de la limpieza
├── ModeladoIA/
│   ├── modeloDolar/modelo_dolar.py
│   ├── modeloGlucosa/modelo_glucosa.py
│   ├── modeloEnergia/modelo_energia.py
│   └── modelosExportados/        Los tres .joblib
└── PaginaWeb-RegrecionLineal/    Aplicación Flask
    ├── app.py
    ├── modelos.py
    ├── graficas.py
    └── templates/index.html
```

**Herramientas:** Python 3.12, scikit-learn 1.9.1, pandas, joblib 1.6.0,
matplotlib 3.11.2, Flask 3.1.3, PySpark.
