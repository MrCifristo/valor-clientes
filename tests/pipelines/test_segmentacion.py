import matplotlib.pyplot as plt
import pandas as pd
import pytest

from valor_clientes.pipelines.entrenamiento.nodes import (
    dividir_clientes,
    optimizar_lineal,
)
from valor_clientes.pipelines.segmentacion.nodes import (
    asignar_grupo,
    comprobar_variables_grupo,
    graficar_categorias_segmento,
    graficar_segmentos,
    perfilar_segmentos,
    segmentar_clientes,
)
from valor_clientes.pipelines.transformacion.nodes import construir_tabla_modelo

from .test_entrenamiento import OPTUNA, PARAMETROS

SEGMENTACION = {
    "semilla": 0,
    "variables": ["unidades_por_compra", "ticket_medio"],
    "nombres": [
        "Compra pequeña",
        "Compra mediana",
        "Compra grande",
        "Compra muy grande",
    ],
    "muestra_silueta": 200,
}
FRACCION_CAMPANA = 0.2


@pytest.fixture(scope="module")
def segmentado(ventas_sinteticas, ventanas):
    tabla = construir_tabla_modelo(ventas_sinteticas, ventanas)
    grupos, modelo = segmentar_clientes(tabla, SEGMENTACION)
    return {"tabla": tabla, "grupos": grupos, "modelo": modelo}


def test_un_grupo_por_cliente_con_los_nombres_configurados(segmentado):
    grupos, tabla = segmentado["grupos"], segmentado["tabla"]
    assert len(grupos) == len(tabla)
    assert grupos["cliente_id"].is_unique
    assert set(grupos["grupo"]) == set(SEGMENTACION["nombres"])


def test_los_nombres_van_de_menor_a_mayor_gasto(segmentado):
    t = segmentado["tabla"].merge(segmentado["grupos"], on="cliente_id")
    gasto = t.groupby("grupo")["ingreso"].mean().reindex(SEGMENTACION["nombres"])
    assert gasto.is_monotonic_increasing


def test_asignar_grupo_reproduce_la_segmentacion(segmentado):
    tabla = segmentado["tabla"].set_index("cliente_id")
    grupos = segmentado["grupos"].set_index("cliente_id")["grupo"]
    nuevos = asignar_grupo(segmentado["modelo"], tabla)
    assert (nuevos.reindex(grupos.index) == grupos).all()


def test_perfil_y_mezcla_de_categorias(segmentado, ventas_sinteticas, ventanas):
    perfil, mezcla, resumen = perfilar_segmentos(
        segmentado["grupos"],
        segmentado["modelo"],
        segmentado["tabla"],
        ventas_sinteticas,
        ventanas,
    )
    assert list(perfil["grupo"]) == SEGMENTACION["nombres"]
    assert perfil["pct_clientes"].sum() == pytest.approx(100, abs=0.1)
    assert perfil["pct_gasto_objetivo"].sum() == pytest.approx(100, abs=0.1)
    assert perfil["gasto_medio_observacion"].is_monotonic_increasing
    assert (
        (perfil["pct_siguen_en_grupo"] >= 0) & (perfil["pct_siguen_en_grupo"] <= 100)
    ).all()
    # Cada categoría suma 100% del gasto entre los grupos y 100% de las compras dentro del grupo.
    assert mezcla.groupby("categoria")[
        "pct_gasto_categoria"
    ].sum().to_numpy() == pytest.approx(100, abs=0.1)
    assert mezcla.groupby("grupo")["pct_compras"].sum().to_numpy() == pytest.approx(
        100, abs=0.1
    )
    # En los datos simulados la categoría es al azar: la mezcla no depende del grupo.
    assert resumen["mezcla_categorias"]["v_cramer"] < 0.1
    assert 0 <= resumen["pct_siguen_en_grupo"] <= 100
    plt.close(graficar_segmentos(perfil))
    plt.close(graficar_categorias_segmento(mezcla))


def test_comprobacion_compara_base_y_ampliado(segmentado, ventas_sinteticas, ventanas):
    entrenamiento, prueba = dividir_clientes(segmentado["tabla"], PARAMETROS)
    _, resumen_lineal, _ = optimizar_lineal(entrenamiento, PARAMETROS, OPTUNA)
    res = comprobar_variables_grupo(
        entrenamiento,
        prueba,
        ventas_sinteticas,
        ventanas,
        resumen_lineal,
        PARAMETROS,
        SEGMENTACION,
        FRACCION_CAMPANA,
    )
    assert set(res["base"]) == set(res["ampliado"]) == {"rmse", "r2", "captura"}
    agregadas = res["variables_agregadas"]
    assert any(v.startswith("grupo_") for v in agregadas)
    assert any(v.startswith("favorita_") for v in agregadas)
    assert any(v.startswith("gasto_cat_") for v in agregadas)
    assert isinstance(res["mejora_relevante"], bool)
    assert res["conclusion"]


def test_comprobacion_tolera_categorias_ausentes_en_prueba(
    segmentado, ventas_sinteticas, ventanas
):
    # Una categoría que solo compran clientes de entrenamiento no debe romper.
    entrenamiento, prueba = dividir_clientes(segmentado["tabla"], PARAMETROS)
    ventas = ventas_sinteticas.copy()
    solo_entrenamiento = ventas["cliente_id"] == entrenamiento["cliente_id"].iloc[0]
    ventas.loc[solo_entrenamiento, "categoria"] = "Snails"
    _, resumen_lineal, _ = optimizar_lineal(entrenamiento, PARAMETROS, OPTUNA)
    res = comprobar_variables_grupo(
        entrenamiento,
        prueba,
        ventas,
        ventanas,
        resumen_lineal,
        PARAMETROS,
        SEGMENTACION,
        FRACCION_CAMPANA,
    )
    assert pd.notna(res["ampliado"]["rmse"])
