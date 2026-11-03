# Modelo supervisado de clasificación de preguntas UPQ

Este entregable cubre únicamente el componente de aprendizaje automático. El
corpus (`datos/corpus_upq.csv`) lo integrará el compañero responsable de esa
parte; aquí no se crea ni modifica ese dataset.

## Requisitos

Python 3.10 o posterior. En Windows, desde PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

El CSV debe estar en `datos/corpus_upq.csv` y contener como mínimo las columnas
`texto` e `intencion`. Puede incluir otras columnas como `respuesta` y `fuente`;
el modelo solo usa pregunta e intención.

## Entrenar y evaluar

Con el CSV disponible, ejecuta desde la raíz del proyecto:

```powershell
python entrenar_modelo.py
```

El script normaliza preguntas (minúsculas, espacios y filas vacías), separa los
datos una sola vez de forma estratificada (75 % entrenamiento, 25 % prueba,
semilla 42) y compara Regresión Logística con Naive Bayes Multinomial. Ambos
usan TF-IDF de unigramas y bigramas y el mismo conjunto de prueba.

Se muestran F1 macro, precisión macro, recall macro, accuracy y matriz de
confusión. El algoritmo con mayor F1 macro se ajusta nuevamente con todo el
corpus y se guarda como `modelo.pkl` (pipeline completo) y `vectorizador.pkl`.
Las métricas detalladas quedan en `resultados/metricas_modelos.json`.

## Notebook

Abre `analisis_modelo.ipynb` en VS Code o Jupyter y ejecuta **Run All**. El
cuaderno muestra la carga y limpieza del CSV, la configuración TF-IDF, la
partición, la comparación de modelos y sus matrices de confusión, además de la
serialización del mejor pipeline.

La selección se basa en F1 macro para ponderar por igual cada intención. Las
métricas dependen de la calidad y diversidad del corpus; si contiene
paráfrasis muy similares, una partición aleatoria puede sobreestimar el
desempeño ante preguntas reales.
