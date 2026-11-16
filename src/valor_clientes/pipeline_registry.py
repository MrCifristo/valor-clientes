"""Registro de los pipelines del proyecto."""

from __future__ import annotations

from kedro.framework.project import find_pipelines
from kedro.pipeline import Pipeline


def register_pipelines() -> dict[str, Pipeline]:
    """Registra los pipelines; ``__default__`` los corre todos.

    Returns:
        Un diccionario de nombre de pipeline a ``Pipeline``.
    """
    pipelines = find_pipelines(raise_errors=True)
    pipelines["__default__"] = sum(pipelines.values())
    return pipelines
