"""Pipeline de segmentación: grupos por valor, perfil por categoría y comprobación."""

from kedro.pipeline import Node, Pipeline

from .nodes import (
    comprobar_variables_grupo,
    graficar_categorias_segmento,
    graficar_segmentos,
    perfilar_segmentos,
    segmentar_clientes,
)


def create_pipeline(**kwargs) -> Pipeline:
    """Crea el pipeline ``segmentacion``."""
    return Pipeline(
        [
            Node(
                func=segmentar_clientes,
                inputs=["tabla_modelo", "params:segmentacion"],
                outputs=["grupos_clientes", "modelo_grupos"],
                name="segmentar_clientes",
            ),
            Node(
                func=perfilar_segmentos,
                inputs=[
                    "grupos_clientes",
                    "modelo_grupos",
                    "tabla_modelo",
                    "ventas_primarias",
                    "params:ventanas",
                ],
                outputs=[
                    "perfil_segmentos",
                    "mezcla_categorias_segmento",
                    "resumen_segmentacion",
                ],
                name="perfilar_segmentos",
            ),
            Node(
                func=comprobar_variables_grupo,
                inputs=[
                    "clientes_entrenamiento",
                    "clientes_prueba",
                    "ventas_primarias",
                    "params:ventanas",
                    "resumen_lineal",
                    "params:modelo",
                    "params:segmentacion",
                    "params:evaluacion.fraccion_campana",
                ],
                outputs="comprobacion_variables_grupo",
                name="comprobar_variables_grupo",
            ),
            Node(
                func=graficar_segmentos,
                inputs="perfil_segmentos",
                outputs="grafica_segmentos",
                name="graficar_segmentos",
            ),
            Node(
                func=graficar_categorias_segmento,
                inputs="mezcla_categorias_segmento",
                outputs="grafica_categorias_segmento",
                name="graficar_categorias_segmento",
            ),
        ]
    )
