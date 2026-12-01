# Asistente local de preguntas frecuentes de la UPQ

Clasificador supervisado de preguntas frecuentes integrado con Streamlit. El
entrenamiento y las respuestas se ejecutan localmente; el proyecto no depende de
APIs comerciales ni servicios en la nube.

## Requisitos

- Python 3.10 o posterior.
- PowerShell en Windows (o una terminal compatible).

## Instalación

Desde la raíz del repositorio:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Entrenar y evaluar

```powershell
python entrenar_modelo.py
```

El programa valida el corpus y reserva una partición estratificada de prueba
(75 % entrenamiento, 25 % prueba; semilla 42). El valor de `C` de Regresión
Logística se selecciona con validación cruzada estratificada de 3 particiones
usando solo el conjunto de entrenamiento; así se evita ajustar hiperparámetros
con las preguntas reservadas para la evaluación final. Después compara Regresión
Logística con Naive Bayes Multinomial sobre el mismo conjunto de prueba y la misma
configuración TF-IDF. Calcula F1 macro, precisión macro, recall macro, accuracy y
matriz de confusión. También mide la precisión y cobertura de respuestas aceptadas
por el umbral de confianza. El modelo con mayor F1 macro se vuelve a entrenar con
todo el corpus, usando el valor de `C` determinado durante la validación cruzada.

La vectorización utiliza TF-IDF de n-gramas de caracteres (`char_wb`, longitudes
de 2 a 5 caracteres, normalización de acentos). Los resultados quedan en
`resultados/metricas_modelos.json`; el pipeline seleccionado se guarda en
`modelo.pkl` y su vectorizador en `vectorizador.pkl`.

## Ejecutar la aplicación

Con el entorno virtual activado:

```powershell
streamlit run app.py
```

Streamlit abrirá la aplicación en `http://localhost:8501`. `app.py` carga el
modelo, predice la intención y obtiene la respuesta correspondiente del corpus.
Si la confianza es menor a 0.25 o la intención es `fuera_de_tema`, muestra un
mensaje de fallback.

## Corpus

`datos/corpus_upq.csv` contiene las columnas `texto`, `intencion`, `respuesta` y
`fuente`. Cada intención debe tener al menos 20 preguntas distintas; el
entrenamiento se detiene si no se cumple ese mínimo. Algunas variantes de
preguntas son paráfrasis sintéticas para ampliar la cobertura. No añaden hechos:
la respuesta se mantiene respaldada por la fuente indicada en el corpus. Las
métricas con una partición aleatoria de paráfrasis pueden sobreestimar el
desempeño ante preguntas reales nuevas; conviene validar también con preguntas
recopiladas aparte.

El calendario aplica a toda la UPQ. El plan de estudios y el horario de grupo
son específicos de TIID y TIID215, respectivamente, como se indica en las
respuestas. Las respuestas de información particular de estudiantes no revelan
datos personales.

## Notebook de análisis

Abre `analisis_modelo.ipynb` en VS Code o Jupyter y ejecuta todas las celdas para
ver la carga y limpieza del corpus, la distribución de ejemplos, el split, la
comparación de clasificadores, las métricas y matrices de confusión, y la
serialización del modelo.
