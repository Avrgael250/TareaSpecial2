"""Evalúa clasificadores supervisados y guarda el pipeline seleccionado."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "datos" / "corpus_upq.csv"
MODELO_PATH = BASE_DIR / "modelo.pkl"
VECTORIZADOR_PATH = BASE_DIR / "vectorizador.pkl"
METRICAS_PATH = BASE_DIR / "resultados" / "metricas_modelos.json"
RANDOM_STATE = 42
MIN_EJEMPLOS_POR_INTENCION = 20
UMBRAL_CONFIANZA = 0.25


def cargar_corpus(ruta=CSV_PATH):
    datos = pd.read_csv(ruta)
    columnas_requeridas = {"texto", "intencion"}
    faltantes = columnas_requeridas.difference(datos.columns)
    if faltantes:
        raise ValueError(
            "Faltan columnas requeridas en el CSV: " + ", ".join(sorted(faltantes))
        )
    datos = datos.dropna(subset=["texto", "intencion"]).copy()
    datos["texto"] = datos["texto"].astype(str).str.strip().str.lower()
    datos["intencion"] = datos["intencion"].astype(str).str.strip()
    datos = datos[(datos["texto"] != "") & (datos["intencion"] != "")]
    if datos.empty or datos["intencion"].nunique() < 2:
        raise ValueError("El corpus debe contener ejemplos de al menos dos intenciones.")
    if datos["texto"].duplicated().any():
        raise ValueError("El corpus contiene preguntas duplicadas.")
    cantidades = datos.groupby("intencion")["texto"].size()
    insuficientes = cantidades[cantidades < MIN_EJEMPLOS_POR_INTENCION]
    if not insuficientes.empty:
        detalle = ", ".join(
            f"{intencion} ({cantidad})"
            for intencion, cantidad in insuficientes.items()
        )
        raise ValueError(
            f"Cada intención requiere al menos {MIN_EJEMPLOS_POR_INTENCION} "
            f"preguntas; faltan ejemplos en: {detalle}."
        )
    return datos


def crear_modelos():
    vectorizador = TfidfVectorizer(
        analyzer="char_wb",
        strip_accents="unicode",
        ngram_range=(2, 5),
        sublinear_tf=True,
    )
    clasificador_logistico = Pipeline(
        [
            ("tfidf", vectorizador),
            (
                "clasificador",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return {
        "Regresión logística": GridSearchCV(
            clasificador_logistico,
            param_grid={"clasificador__C": [0.5, 1, 2, 4, 8, 16]},
            scoring="f1_macro",
            cv=StratifiedKFold(
                n_splits=3,
                shuffle=True,
                random_state=RANDOM_STATE,
            ),
            n_jobs=1,
        ),
        "Naive Bayes": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        strip_accents="unicode",
                        ngram_range=(2, 5),
                        sublinear_tf=True,
                    ),
                ),
                ("clasificador", MultinomialNB()),
            ]
        ),
    }


def evaluar_modelos(datos):
    X_train, X_test, y_train, y_test = train_test_split(
        datos["texto"],
        datos["intencion"],
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=datos["intencion"],
    )
    resultados = {}
    modelos = crear_modelos()
    for nombre, modelo in modelos.items():
        modelo.fit(X_train, y_train)
        predicciones = modelo.predict(X_test)
        probabilidades = modelo.predict_proba(X_test)
        confianza = probabilidades.max(axis=1)
        respondidas = (predicciones != "fuera_de_tema") & (
            confianza >= UMBRAL_CONFIANZA
        )
        etiquetas_reales = y_test.to_numpy()
        preguntas_de_dominio = etiquetas_reales != "fuera_de_tema"
        precision_respuestas = (
            float((predicciones[respondidas] == etiquetas_reales[respondidas]).mean())
            if respondidas.any()
            else 0.0
        )
        cobertura_respuestas = (
            float((respondidas & preguntas_de_dominio).sum() / preguntas_de_dominio.sum())
            if preguntas_de_dominio.any()
            else 0.0
        )
        resultados[nombre] = {
            "f1_macro": float(f1_score(y_test, predicciones, average="macro")),
            "precision_macro": float(
                precision_score(y_test, predicciones, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(y_test, predicciones, average="macro", zero_division=0)
            ),
            "accuracy": float(accuracy_score(y_test, predicciones)),
            "umbral_confianza": UMBRAL_CONFIANZA,
            "precision_respuestas_aceptadas": precision_respuestas,
            "cobertura_preguntas_de_dominio": cobertura_respuestas,
            "respuestas_fuera_de_dominio": int(
                ((etiquetas_reales == "fuera_de_tema") & respondidas).sum()
            ),
            "etiquetas": sorted(datos["intencion"].unique().tolist()),
            "matriz_confusion": confusion_matrix(
                y_test, predicciones, labels=sorted(datos["intencion"].unique())
            ).tolist(),
            "reporte_clasificacion": classification_report(
                y_test,
                predicciones,
                labels=sorted(datos["intencion"].unique()),
                output_dict=True,
                zero_division=0,
            ),
        }
        if hasattr(modelo, "best_params_"):
            resultados[nombre]["f1_macro_validacion_cruzada"] = float(
                modelo.best_score_
            )
            resultados[nombre]["parametros_seleccionados"] = modelo.best_params_
    return resultados, modelos


def entrenar_y_guardar():
    datos = cargar_corpus()
    resultados, modelos = evaluar_modelos(datos)
    METRICAS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICAS_PATH.write_text(
        json.dumps(resultados, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    seleccionado = max(resultados, key=lambda nombre: resultados[nombre]["f1_macro"])
    modelo_evaluado = modelos[seleccionado]
    modelo_final = getattr(modelo_evaluado, "best_estimator_", modelo_evaluado)
    modelo_final.fit(datos["texto"], datos["intencion"])
    joblib.dump(modelo_final, MODELO_PATH)
    joblib.dump(modelo_final.named_steps["tfidf"], VECTORIZADOR_PATH)

    print(f"Ejemplos: {len(datos)} | Intenciones: {datos['intencion'].nunique()}")
    for nombre, metricas in resultados.items():
        print(
            f"{nombre}: F1 macro={metricas['f1_macro']:.3f}, "
            f"precisión={metricas['precision_macro']:.3f}, "
            f"recall={metricas['recall_macro']:.3f}"
        )
        if "f1_macro_validacion_cruzada" in metricas:
            print(
                f"F1 macro en validación cruzada: "
                f"{metricas['f1_macro_validacion_cruzada']:.3f} | "
                f"Parámetros: {metricas['parametros_seleccionados']}"
            )
        print("Matriz de confusión (orden de etiquetas en metricas_modelos.json):")
        for fila in metricas["matriz_confusion"]:
            print(fila)
    print(f"Modelo seleccionado por F1 macro: {seleccionado}")
    print(f"Artefactos guardados en {MODELO_PATH.parent}")


if __name__ == "__main__":
    entrenar_y_guardar()
