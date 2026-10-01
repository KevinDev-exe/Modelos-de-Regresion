# Interfaz web - Predicciones con regresion lineal

Aplicacion web del laboratorio de mineria de datos. Permite ingresar los valores
de las variables independientes de los tres ejercicios y obtener la prediccion
usando los modelos entrenados previamente.

## Como ejecutarla

Desde esta carpeta:

```
python app.py
```

Luego abrir en el navegador: **http://127.0.0.1:5000**

Para detener el servidor: `Ctrl + C` en la terminal.

## Requisitos

```
pip install flask scikit-learn joblib matplotlib
```

Los modelos deben existir en `../ModeladoIA/modelosExportados/`. Si faltan, la
aplicacion lo avisa al arrancar y hay que ejecutar primero los scripts de
`ModeladoIA` (`modelo_dolar.py`, `modelo_glucosa.py`, `modelo_energia.py`).

## Archivos

| Archivo | Contenido |
|---|---|
| `app.py` | Servidor Flask, rutas y validaciones del formulario. |
| `modelos.py` | Variables, rangos, carga de los `.joblib` y logica de prediccion. |
| `graficas.py` | Generacion de las graficas bajo demanda a partir de los datos digitados. |
| `templates/index.html` | Pagina unica con estilos, formulario, resultado y graficas. |

## Que hace

- Selector de ejercicio: Dolar, Glucosa o Energia.
- Formulario con un campo numerico y un deslizador por variable, precargados
  con un valor tipico.
- Validacion en el servidor: campos obligatorios y errores si el valor no es
  numerico.
- Prediccion, ecuacion del modelo aplicada y contexto de los datos
  (minimo, maximo y media de la variable dependiente).
- Aviso cuando un valor queda fuera del rango con el que se entreno el modelo.

## Graficas

Abajo del contexto de los datos aparecen 5 graficas que se construyen en el
momento con los valores que se digitaron. No son imagenes guardadas en el disco:
se dibujan con matplotlib en memoria y se incrustan en la pagina.

| Grafica | Que muestra |
|---|---|
| Ajuste del modelo | Valor real contra predicho en los datos de prueba, con el caso del usuario marcado. |
| Influencia de cada variable | Una por variable independiente, con la tendencia lineal y la posicion del caso. |
| Posicion de la prediccion | Histograma del objetivo con la prediccion y la media, mas el percentil en que cae. |

Las variables con pocas categorias (hora, dia de la semana) se muestran con
graficos de cajas; las continuas (edad, IMC, temperatura) con dispersion.

Para que las graficas correspondan a la evaluacion real y no al ajuste sobre los
datos de entrenamiento, `graficas.py` reproduce la misma particion usada en los
scripts de `ModeladoIA`: `test_size=0.2` y `random_state=42`.

## Nota sobre el uso de los modelos

La aplicacion no reentrena nada. Carga los `.joblib` exportados por los scripts
de `ModeladoIA`, que es justamente el paso que pide el enunciado del laboratorio
para el despliegue de un modelo entrenado.

Los modelos son lineales y se entrenaron con las cuatro columnas originales de
los datos limpios, sin variables derivadas. La prediccion es valida dentro del
rango de entrenamiento: fuera de ese rango el modelo extrapola y el resultado
deja de ser confiable, por eso la interfaz lo advierte.
