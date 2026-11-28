"""Dataset node: loads a labelled binary dataset (no split, no preprocessing)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris

from src.datasets import load_binary_iris_arrays, load_breast_cancer_arrays

from ..data import DATASET, Dataset
from ..node import NodeType, PortSpec, RunContext, register_node
from ..parameters import ChoiceParam, Param, StringParam

SOURCES = [("iris-binary", "Iris (setosa / versicolor)"),
           ("breast-cancer", "Breast Cancer Wisconsin"),
           ("csv", "Archivo CSV")]


def load_builtin(source: str) -> Dataset:
    # Arrays come from the core loaders (src.datasets), the same ones the experiments use.
    if source == "iris-binary":
        values, labels = load_binary_iris_arrays()
        return Dataset("Iris binario", values, labels, list(load_iris().feature_names),
                       ["setosa", "versicolor"],
                       {"source": "sklearn.datasets.load_iris", "classes": "setosa=-1, versicolor=+1"})
    if source == "breast-cancer":
        values, labels = load_breast_cancer_arrays()
        names = load_breast_cancer()
        return Dataset("Breast Cancer Wisconsin", values, labels, list(names.feature_names),
                       list(names.target_names), {"source": "sklearn.datasets.load_breast_cancer"})
    raise ValueError(f"fuente desconocida {source!r}")


def load_csv(path: str, label_column: str, delimiter: str) -> Dataset:
    file = Path(path)
    if not file.is_file():
        raise ValueError(f"no existe el archivo {path!r}")
    with file.open(newline="", encoding="utf-8-sig") as handle:
        rows = [row for row in csv.reader(handle, delimiter=delimiter or ",") if row and any(c.strip() for c in row)]
    if len(rows) < 4:
        raise ValueError("el CSV necesita cabecera y al menos 3 filas")
    header, body = rows[0], rows[1:]
    if label_column not in header:
        raise ValueError(f"la columna de etiqueta {label_column!r} no está en la cabecera")
    index = header.index(label_column)
    if any(len(row) != len(header) for row in body):
        raise ValueError("todas las filas del CSV deben tener el mismo número de columnas que la cabecera")
    labels = [row[index] for row in body]
    try:
        features = np.array([[float(v) for j, v in enumerate(row) if j != index] for row in body])
    except ValueError as exc:
        raise ValueError("todas las columnas salvo la etiqueta deben ser numéricas") from exc
    if not np.all(np.isfinite(features)):
        raise ValueError("las características numéricas del CSV deben ser finitas")
    classes = sorted(set(labels))
    if len(classes) != 2:
        raise ValueError(f"se esperaban 2 clases y hay {len(classes)}")
    return Dataset(file.stem, features, np.array([classes.index(v) for v in labels]),
                   [h for j, h in enumerate(header) if j != index], classes,
                   {"source": str(file), "label_column": label_column})


def estimate_dataset_size(params: Mapping[str, Any]) -> tuple[int, str] | None:
    """Return ``(n_samples, display_name)`` without loading full arrays when possible."""
    source = params.get("source", "iris-binary")
    if source == "iris-binary":
        return 100, "Iris binario"
    if source == "breast-cancer":
        return 569, "Breast Cancer Wisconsin"
    if source == "csv":
        raw_path = str(params.get("csv_path") or "").strip()
        if not raw_path:
            return None
        file = Path(raw_path)
        if not file.is_file():
            return None
        try:
            with file.open(newline="", encoding="utf-8-sig") as handle:
                non_empty = sum(1 for line in handle if line.strip())
        except OSError:
            return None
        if non_empty < 4:
            return None
        return non_empty - 1, file.stem
    return None


@register_node
class DatasetNode(NodeType):
    type_id = "dataset"
    title = "Dataset"
    category = "Datos"
    description = "Carga un conjunto de datos binario. La partición y el preprocesado se hacen en el nodo QML."
    inputs = ()
    outputs = (PortSpec("data", DATASET, "Datos"),)

    def parameter_schema(self, values: Mapping[str, Any] | None = None) -> list[Param]:
        return [
            ChoiceParam("source", "Fuente", "iris-binary", choices=SOURCES),
            StringParam("csv_path", "Ruta del CSV", "", is_path=True, visible_when={"source": ("csv",)}),
            StringParam("label_column", "Columna de etiqueta", "label", visible_when={"source": ("csv",)}),
            StringParam("delimiter", "Separador", ",", visible_when={"source": ("csv",)}),
        ]

    def cross_validate(self, values: Mapping[str, Any]) -> list[str]:
        if values["source"] == "csv" and not values.get("csv_path"):
            return ["Indica la ruta del CSV."]
        return []

    def run(self, inputs, params, context: RunContext) -> dict[str, Any]:
        if params["source"] == "csv":
            dataset = load_csv(params["csv_path"], params["label_column"], params["delimiter"])
        else:
            dataset = load_builtin(params["source"])
        summary = dataset.summary()
        context.log(f"{summary['name']}: {summary['samples']} muestras, {summary['features']} características, "
                    f"clases {summary['classes']}")
        return {"data": dataset}
