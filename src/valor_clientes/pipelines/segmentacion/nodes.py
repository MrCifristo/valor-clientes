"""Nodos de segmentación: grupos de clientes por valor, descritos por categoría.

La exploración mostró que del cliente solo se repite cuánto compra cada vez
(unidades y gasto por compra); la frecuencia, la recencia y las categorías
cambian como al azar entre periodos. Por eso los grupos se forman con las
variables de valor y las categorías se usan para **describirlos**: cuánto deja
cada grupo en cada categoría y si su mezcla de categorías es distinta.

Además se comprueba si darle al modelo variables de grupo (el grupo, la
categoría favorita y el gasto por categoría) mejora la predicción del gasto.
"""

from __future__ import annotations

import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from valor_clientes import estilo
from valor_clientes.clientes import (
    filtrar_ventana,
    nombre_columna_categoria,
    resumir_clientes,
)
from valor_clientes.modelo import (
    captura_top,
    construir_modelo,
    seleccionar_variables,
)

logger = logging.getLogger(__name__)

ALFA = 0.05
# Umbral convencional de un efecto pequeño para la V de Cramér.
V_CRAMER_PEQUENO = 0.1


def segmentar_clientes(
    tabla: pd.DataFrame, parametros: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Agrupa a los clientes con K-Means sobre sus variables de valor de ene–feb.

    El número de grupos es el número de ``nombres``. Los grupos se renombran de
    menor a mayor gasto medio, así el último nombre siempre es el de más valor.

    Args:
        tabla: Tabla del modelo (un cliente por fila, con ``cliente_id`` e
            ``ingreso``).
        parametros: ``variables``, ``nombres``, ``semilla`` y ``muestra_silueta``.

    Returns:
        Un cliente por fila con su ``grupo`` y el modelo de grupos (escalador,
        K-Means, variables, nombres de menor a mayor gasto, nombre por
        etiqueta y silueta) para reasignar
        clientes con otro periodo.
    """
    variables = parametros["variables"]
    nombres = parametros["nombres"]
    escalador = StandardScaler().fit(tabla[variables])
    x = escalador.transform(tabla[variables])
    kmeans = KMeans(
        n_clusters=len(nombres), n_init=10, random_state=parametros["semilla"]
    ).fit(x)
    orden = tabla["ingreso"].groupby(kmeans.labels_).mean().sort_values().index
    modelo = {
        "variables": variables,
        "nombres": list(nombres),
        "escalador": escalador,
        "kmeans": kmeans,
        "nombre_por_etiqueta": {
            int(etiqueta): nombre
            for etiqueta, nombre in zip(orden, nombres, strict=True)
        },
        "silueta": float(
            silhouette_score(
                x,
                kmeans.labels_,
                sample_size=min(parametros["muestra_silueta"], len(x)),
                random_state=parametros["semilla"],
            )
        ),
    }
    grupos = pd.DataFrame(
        {
            "cliente_id": tabla["cliente_id"].to_numpy(),
            "grupo": asignar_grupo(modelo, tabla).to_numpy(),
        }
    )
    logger.info(
        "Segmentación: %s (silueta %.3f)",
        grupos["grupo"].value_counts().to_dict(),
        modelo["silueta"],
    )
    return grupos, modelo


def asignar_grupo(modelo: dict[str, Any], datos: pd.DataFrame) -> pd.Series:
    """Asigna el grupo más cercano a cada cliente con un modelo ya ajustado.

    Args:
        modelo: Salida de :func:`segmentar_clientes`.
        datos: Clientes con las variables del modelo.

    Returns:
        El nombre del grupo de cada cliente, con el índice de ``datos``.
    """
    x = modelo["escalador"].transform(datos[modelo["variables"]])
    etiquetas = modelo["kmeans"].predict(x)
    return pd.Series(etiquetas, index=datos.index).map(modelo["nombre_por_etiqueta"])


def _gasto_por_categoria(
    ventas: pd.DataFrame, ventanas: dict[str, str]
) -> pd.DataFrame:
    """Gasto de cada cliente en cada categoría durante ene–feb (``gasto_cat_*``)."""
    v = filtrar_ventana(ventas, ventanas["inicio_observacion"], ventanas["corte"])
    gasto = v.pivot_table(
        index="cliente_id",
        columns="categoria",
        values="ingreso",
        aggfunc="sum",
        fill_value=0.0,
    )
    gasto.columns = [
        "gasto_" + nombre_columna_categoria(c) for c in gasto.columns.astype(str)
    ]
    return gasto


def perfilar_segmentos(
    grupos: pd.DataFrame,
    modelo_grupos: dict[str, Any],
    tabla: pd.DataFrame,
    ventas: pd.DataFrame,
    ventanas: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Describe cada grupo: tamaño, valor, estabilidad y categorías.

    La estabilidad se mide reasignando a cada cliente con su comportamiento de
    mar–abr (mismo escalador y mismos centros): ¿sigue en el mismo grupo? La
    mezcla de categorías se compara entre grupos con una prueba chi-cuadrado
    sobre las compras y su tamaño de efecto (V de Cramér: 0 = misma mezcla).

    Args:
        grupos: Salida de :func:`segmentar_clientes`.
        modelo_grupos: Modelo de grupos de :func:`segmentar_clientes`.
        tabla: Tabla del modelo (gasto de ene–feb y objetivo de mar–abr).
        ventas: Ventas primarias.
        ventanas: ``inicio_observacion``, ``corte`` y ``fin_objetivo``.

    Returns:
        El perfil por grupo, la mezcla de categorías por grupo (una fila por
        grupo y categoría) y un resumen con la estabilidad y la prueba de mezcla.
    """
    nombres = modelo_grupos["nombres"]
    t = tabla.merge(grupos, on="cliente_id").set_index("cliente_id")

    recientes = resumir_clientes(ventas, ventanas["corte"], ventanas["fin_objetivo"])
    comunes = t.index.intersection(recientes.index)
    sigue = (
        asignar_grupo(modelo_grupos, recientes.loc[comunes]) == t.loc[comunes, "grupo"]
    )

    g = t.groupby("grupo")
    perfil = pd.DataFrame(
        {
            "clientes": g.size(),
            "pct_clientes": g.size() / len(t) * 100,
            "gasto_medio_observacion": g["ingreso"].mean(),
            "compras_medias_observacion": g["n_compras"].mean(),
            "unidades_por_compra": g["unidades_por_compra"].mean(),
            "ticket_medio": g["ticket_medio"].mean(),
            "gasto_medio_objetivo": g["ingreso_objetivo"].mean(),
            "pct_gasto_objetivo": g["ingreso_objetivo"].sum()
            / t["ingreso_objetivo"].sum()
            * 100,
            "pct_siguen_en_grupo": sigue.groupby(t.loc[comunes, "grupo"]).mean() * 100,
        }
    ).reindex(nombres)

    v = filtrar_ventana(ventas, ventanas["inicio_observacion"], ventanas["corte"])
    v = v.assign(grupo=v["cliente_id"].map(t["grupo"])).dropna(subset=["grupo"])
    compras = pd.crosstab(v["grupo"], v["categoria"]).reindex(nombres)
    gasto = v.pivot_table(
        index="grupo", columns="categoria", values="ingreso", aggfunc="sum"
    ).reindex(nombres)
    mezcla = pd.DataFrame(
        {
            "pct_compras": (compras.div(compras.sum(axis=1), axis=0) * 100).stack(),
            "gasto_por_cliente": gasto.div(perfil["clientes"], axis=0).stack(),
            "pct_gasto_categoria": (gasto / gasto.sum(axis=0) * 100).stack(),
        }
    )
    mezcla.index.names = ["grupo", "categoria"]

    chi = stats.chi2_contingency(compras.to_numpy())
    n = compras.to_numpy().sum()
    v_cramer = float(np.sqrt(chi.statistic / (n * (min(compras.shape) - 1))))
    resumen = {
        "grupos": nombres,
        "variables": modelo_grupos["variables"],
        "silueta": round(modelo_grupos["silueta"], 4),
        "clientes_comparados_objetivo": int(len(comunes)),
        "pct_siguen_en_grupo": round(float(sigue.mean() * 100), 2),
        "mezcla_categorias": {
            "prueba": "Chi-cuadrado de compras por grupo y categoría (ene–feb)",
            "chi2": round(float(chi.statistic), 2),
            "p_valor": float(chi.pvalue),
            "v_cramer": round(v_cramer, 4),
            "lectura": _leer_mezcla(float(chi.pvalue), v_cramer),
        },
    }
    logger.info(
        "Grupos: %.1f%% siguen en su grupo; V de Cramér de la mezcla %.4f",
        resumen["pct_siguen_en_grupo"],
        v_cramer,
    )
    return (
        perfil.round(2).rename_axis("grupo").reset_index(),
        mezcla.round(3).reset_index(),
        resumen,
    )


def _leer_mezcla(p_valor: float, v_cramer: float) -> str:
    """Traduce la prueba de mezcla de categorías a una frase."""
    if p_valor >= ALFA:
        return (
            "Sin diferencia significativa: todos los grupos compran la misma "
            "mezcla de categorías."
        )
    if v_cramer < V_CRAMER_PEQUENO:
        return (
            "La diferencia es significativa solo por el número de compras: la V "
            "de Cramér es despreciable y la mezcla es prácticamente la misma."
        )
    return "La mezcla de categorías cambia entre grupos."


def comprobar_variables_grupo(  # noqa: PLR0913 (un nodo de Kedro recibe sus entradas)
    entrenamiento: pd.DataFrame,
    prueba: pd.DataFrame,
    ventas: pd.DataFrame,
    ventanas: dict[str, str],
    resumen_lineal: dict[str, Any],
    parametros_modelo: dict[str, Any],
    parametros: dict[str, Any],
    fraccion_campana: float,
) -> dict[str, Any]:
    """¿Predice mejor el modelo si recibe variables de grupo y de categoría?

    Se entrena el ElasticNet con los hiperparámetros que eligió Optuna dos
    veces, con los mismos clientes: con las variables del modelo (base) y con
    esas más el grupo de valor, la categoría favorita y el gasto por categoría
    (ampliado). Los grupos se ajustan solo con los clientes de entrenamiento.

    Args:
        entrenamiento: Clientes de entrenamiento.
        prueba: Clientes de prueba.
        ventas: Ventas primarias (para el gasto por categoría).
        ventanas: Ventanas del proyecto.
        resumen_lineal: Resumen del estudio de Optuna del modelo lineal.
        parametros_modelo: Parámetros ``modelo`` (objetivo, semilla y
            ``tolerancia_rmse``, la misma de la selección de modelo).
        parametros: Parámetros ``segmentacion`` (variables y nombres de los grupos).
        fraccion_campana: Proporción de clientes de la campaña (de ``evaluacion``).

    Returns:
        RMSE, R² y captura del top en prueba de ambos modelos, las variables
        agregadas y si la mejora supera la tolerancia.
    """
    base = resumen_lineal["variables"]
    objetivo = parametros_modelo["objetivo"]
    _, modelo_grupos = segmentar_clientes(entrenamiento, parametros)
    gasto_cat = _gasto_por_categoria(ventas, ventanas)

    def ampliar(datos: pd.DataFrame) -> pd.DataFrame:
        cats = seleccionar_variables(datos.columns, ["cat_*"])
        extra = pd.get_dummies(
            pd.DataFrame(
                {
                    "grupo": asignar_grupo(modelo_grupos, datos),
                    "favorita": datos[cats].idxmax(axis=1).str.removeprefix("cat_"),
                }
            ),
            dtype=float,
        )
        gasto = gasto_cat.reindex(datos["cliente_id"]).fillna(0.0)
        gasto.index = datos.index
        return pd.concat([datos[base], extra, gasto], axis=1)

    x_ent = ampliar(entrenamiento)
    x_pru = ampliar(prueba).reindex(columns=x_ent.columns, fill_value=0.0)
    agregadas = [c for c in x_ent.columns if c not in base]

    resultados = {}
    for nombre, columnas in (("base", base), ("ampliado", list(x_ent.columns))):
        modelo = construir_modelo(
            "lineal",
            resumen_lineal["mejores_hiperparametros"],
            parametros_modelo["semilla"],
        ).fit(x_ent[columnas], entrenamiento[objetivo])
        pred = modelo.predict(x_pru[columnas])
        resultados[nombre] = {
            "rmse": float(np.sqrt(mean_squared_error(prueba[objetivo], pred))),
            "r2": float(r2_score(prueba[objetivo], pred)),
            "captura": captura_top(prueba[objetivo].to_numpy(), pred, fraccion_campana),
        }

    mejora_rmse = 1 - resultados["ampliado"]["rmse"] / resultados["base"]["rmse"]
    relevante = bool(mejora_rmse > parametros_modelo["tolerancia_rmse"])
    resultado = {
        **resultados,
        "variables_agregadas": agregadas,
        "mejora_relativa_rmse": float(mejora_rmse),
        "diferencia_captura_pp": float(
            (resultados["ampliado"]["captura"] - resultados["base"]["captura"]) * 100
        ),
        "mejora_relevante": relevante,
        "conclusion": (
            "Las variables de grupo y de categoría mejoran el modelo; conviene "
            "incorporarlas."
            if relevante
            else "Las variables de grupo y de categoría no mejoran el modelo: "
            "el grupo resume la misma información de valor que ya tiene y las "
            "categorías no dicen nada del gasto futuro. El modelo final se mantiene."
        ),
    }
    logger.info(
        "Comprobación de variables de grupo: RMSE %.1f -> %.1f (%.2f%%)",
        resultados["base"]["rmse"],
        resultados["ampliado"]["rmse"],
        100 * mejora_rmse,
    )
    return resultado


def graficar_segmentos(perfil: pd.DataFrame) -> plt.Figure:
    """Barras: % de clientes y % del gasto de mar–abr de cada grupo.

    Args:
        perfil: Perfil por grupo de :func:`perfilar_segmentos`.

    Returns:
        Figura de matplotlib.
    """
    x = np.arange(len(perfil))
    ancho = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.4), facecolor=estilo.COLOR_FONDO)
    series = (
        ("pct_clientes", "% de los clientes", estilo.COLOR_RUIDO, -ancho / 2),
        ("pct_gasto_objetivo", "% del gasto de mar–abr", estilo.COLOR_SENAL, ancho / 2),
    )
    for columna, etiqueta, color, desplazamiento in series:
        valores = perfil[columna].to_numpy()
        ax.bar(x + desplazamiento, valores, ancho - 0.03, color=color, label=etiqueta)
        for xi, v in zip(x, valores, strict=True):
            ax.text(
                xi + desplazamiento,
                v + 0.6,
                f"{v:.0f}%",
                ha="center",
                color=estilo.COLOR_TEXTO,
                fontsize=9,
            )
    ax.set_xticks(x, perfil["grupo"])
    ax.set_ylim(
        0, perfil[["pct_clientes", "pct_gasto_objetivo"]].to_numpy().max() * 1.2
    )
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    estilo.estilo_ejes(ax)
    ax.tick_params(axis="x", colors=estilo.COLOR_TEXTO)
    mayor = perfil.iloc[-1]
    estilo.titulo(
        ax,
        f"«{mayor['grupo']}» es el {mayor['pct_clientes']:.0f}% de los clientes "
        f"y deja el {mayor['pct_gasto_objetivo']:.0f}% del gasto",
        "Grupos formados con unidades y gasto por compra de ene–feb; "
        "gasto observado en mar–abr 2018",
    )
    fig.tight_layout()
    return fig


def graficar_categorias_segmento(mezcla: pd.DataFrame) -> plt.Figure:
    """Mapa de calor: % de las compras de cada grupo que va a cada categoría.

    Si las filas se ven iguales, todos los grupos compran la misma mezcla.

    Args:
        mezcla: Mezcla por grupo y categoría de :func:`perfilar_segmentos`.

    Returns:
        Figura de matplotlib.
    """
    tabla = mezcla.pivot(index="grupo", columns="categoria", values="pct_compras")
    tabla = tabla.reindex(mezcla["grupo"].drop_duplicates())
    fig, ax = plt.subplots(figsize=(10, 3.6), facecolor=estilo.COLOR_FONDO)
    ax.imshow(tabla.to_numpy(), cmap="Blues", vmin=0, vmax=tabla.to_numpy().max() * 1.6)
    for (i, j), v in np.ndenumerate(tabla.to_numpy()):
        ax.text(
            j,
            i,
            f"{v:.1f}",
            ha="center",
            va="center",
            color=estilo.COLOR_TEXTO,
            fontsize=9,
        )
    ax.set_xticks(range(tabla.shape[1]), tabla.columns, rotation=30, ha="right")
    ax.set_yticks(range(tabla.shape[0]), tabla.index)
    ax.tick_params(colors=estilo.COLOR_TEXTO, length=0)
    for lado in ax.spines.values():
        lado.set_visible(False)
    estilo.titulo(
        ax,
        "Todos los grupos compran la misma mezcla de categorías",
        "% de las compras de ene–feb de cada grupo que va a cada categoría",
    )
    fig.tight_layout()
    return fig
