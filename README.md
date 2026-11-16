# Valor futuro de los clientes · Proyecto Final ML for Business

[![CI](https://github.com/MrCifristo/valor-clientes/actions/workflows/ci.yml/badge.svg)](https://github.com/MrCifristo/valor-clientes/actions/workflows/ci.yml)

**Reto 3 · Comportamiento de compra de los clientes** — Machine Learning for Business, UFM 2026.
George Albadr · Gian Paolo · Milton Beltrán.

> **Pregunta de negocio:** ¿A qué clientes debe dirigir Marketing su próxima campaña, según cuánto van a comprar en los próximos meses?

| Elemento | Definición |
|---|---|
| Contexto | Cadena de supermercados con 98,759 clientes en 96 ciudades de un país; 6.7 millones de líneas de venta entre enero y mayo de 2018. |
| Stakeholder | Gerencia de Marketing: decide a quién destina el presupuesto de la próxima campaña. |
| Objetivo analítico | Regresión del valor futuro de cada cliente: con su comportamiento de ene–feb, predecir su gasto de mar–abr; luego ordenar y segmentar por valor predicho. |
| Métrica de éxito | Técnica: error del gasto predicho (MAE/RMSE) contra la línea base. Negocio: % del gasto futuro que capta el 20% de clientes elegido por el modelo. |
| Por qué no una segmentación clásica | Los hábitos (frecuencia, recencia, categorías, región) se comportan como azar: los segmentos K-Means por hábitos no se repiten entre periodos (ARI 0.00) y los RFM tampoco (0.10). Solo el valor es estable (ARI 0.78). Ver [`notebooks/01_exploracion.ipynb`](notebooks/01_exploracion.ipynb). |

## Hallazgos de la exploración

![Qué se repite en el cliente](docs/figuras/estabilidad_clientes.png)

- **Cada cliente compra siempre la misma cantidad** por línea (99.98% de los clientes): es el rasgo que define su valor.
- **La frecuencia de compra es azar:** índice de dispersión 0.99 (Poisson puro = 1) y correlación ~0 entre periodos.
- **Sin diferencias regionales:** gasto por cliente igual en las 96 ciudades (prueba F, p = 0.83).
- **Sin patrones de hora, día ni descuento:** 24 horas parejas, ingreso diario con 0.55% de variación, mismas unidades con o sin descuento.
- **Sin patrones por categoría:** seis pruebas contra el azar (`patrones_categoria.json`): afinidad entre categorías (lift 1.00 en los 55 pares), misma categoría en la siguiente compra (9.44% vs. 9.42% al azar), recompra del mismo producto (7.12% vs. 7.13%), categoría por ciudad, vendedor, hora, día y mes (V de Cramér ≤ 0.004) y concentración en pocas categorías vs. gasto (correlación −0.06).

Detalle y decisiones en [`docs/decisiones.md`](docs/decisiones.md). Reporte final, con el proceso del EDA, cómo armamos el código y el porqué de cada parámetro (Anexo A): [`docs/reporte/reporte.pdf`](docs/reporte/reporte.pdf).

## Resultados del modelo

![Captura de la campaña](docs/figuras/captura_campana.png)

Sobre 19,752 clientes de prueba que no se usaron para entrenar ni para ajustar hiperparámetros:

| Enfoque | MAE | RMSE | R² | Gasto futuro que capta el top 20% |
|---|---|---|---|---|
| Al azar | — | — | — | 20.0% |
| Línea base (mismo gasto que en ene–feb) | 4,691 | 6,738 | 0.70 | 33.4% |
| **Modelo lineal (ElasticNet + Optuna)** | **3,273** | **4,688** | **0.85** | **35.3%** |
| Gradient boosting (HistGB + Optuna) | 3,272 | 4,688 | 0.85 | 35.3% |

- **Modelo elegido: lineal.** El gradient boosting con Optuna empata (RMSE de CV 4,763 vs. 4,761); por la regla de selección se queda el modelo más simple, que es más fácil de explicar e implementar.
- **Mejora sobre la línea base:** +1.9 puntos del gasto futuro dentro de la campaña (IC 95% bootstrap: +1.8 a +2.1), unos **39 millones** de gasto de mar–abr adicional cubierto (extrapolado a toda la base desde el conjunto de prueba).
- **Ganancia (escenarios):** no hay datos de margen ni de respuesta a campañas. Como todas las estrategias contactan al mismo número de clientes, la campaña cuesta lo mismo; ganancia adicional = gasto alcanzado adicional × aumento de la compra × margen. Con 5% de aumento y 30% de margen: **≈0.6 millones** sobre la regla actual y ≈4.7 millones sobre el azar (rango 0.2–1.2 y 1.2–9.3 millones; `escenarios_ganancia.json`). Supone que la campaña sube la compra en proporción al gasto de cada cliente; si sumara una cantidad fija por cliente, la ventaja del modelo sería cero. Solo un grupo de control lo confirma.
- **Una sola variable explica casi todo:** las unidades por compra. El resto del gasto es azar (frecuencia Poisson y precios al azar) y ningún modelo lo puede predecir.
- **Lista de campaña:** `data/07_model_output/lista_campana.csv` ordena a los 98,759 clientes por gasto predicho para may–jun (con su comportamiento de mar–abr) y marca el 20% a contactar.

## Grupos de clientes por valor

![Grupos por valor](docs/figuras/segmentos_valor.png)

Siguiendo la recomendación de agrupar a los clientes por lo que compran y por sus ventas, el pipeline `segmentacion` forma 4 grupos con K-Means sobre lo único que se repite del cliente (unidades y gasto por compra de ene–feb) y los describe por ventas y categorías:

| Grupo | Clientes | Unidades por compra | Gasto medio ene–feb | % del gasto mar–abr | Siguen en el grupo |
|---|---|---|---|---|---|
| Compra pequeña | 24.7% | 3.6 | 5,448 | 6.9% | 97.4% |
| Compra mediana | 25.4% | 9.9 | 14,891 | 19.3% | 91.8% |
| Compra grande | 25.6% | 16.3 | 24,579 | 32.1% | 84.9% |
| **Compra muy grande** | **24.3%** | **22.4** | **34,665** | **41.8%** | **90.8%** |

- **Estables:** el 91.1% de los clientes queda en el mismo grupo al reasignarlo con sus compras de mar–abr.
- **Misma mezcla de categorías en todos los grupos** (chi-cuadrado p = 0.11, V de Cramér 0.002): los grupos difieren en volumen, no en qué compran ([`categorias_por_segmento.png`](docs/figuras/categorias_por_segmento.png)).
- **Comprobación:** agregar al modelo el grupo, la categoría favorita y el gasto por categoría no lo mejora (RMSE 4,688 → 4,689; captura del top 20% igual, 35.3%). El modelo final se mantiene.

## Instalación

Requiere Python 3.10 o superior.

```bash
git clone https://github.com/MrCifristo/valor-clientes.git
cd valor-clientes
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"
```

## Datos

El dataset completo (7 CSV, ~520 MB) no cabe en GitHub. Hay dos formas de correr el proyecto:

| Opción | Comando | Datos |
|---|---|---|
| Muestra (rápida, la usa CI) | `kedro run --env muestra` | `data/01_raw/muestra/`: 2,000 clientes al azar con todas sus compras, versionada en el repo |
| Completo | `bash scripts/descargar_datos.sh` y luego `kedro run` | Descarga los CSV del [Release `datos-v1`](https://github.com/MrCifristo/valor-clientes/releases/tag/datos-v1) a `data/01_raw/` |

La muestra se regenera desde el dataset completo con `python scripts/crear_muestra.py`.
Diagrama entidad-relación: [`docs/erd.png`](docs/erd.png).

## Ejecución

```bash
kedro run                        # pipeline completo (3 a 8 min con el dataset completo, según la máquina)
kedro run --env muestra          # con la muestra
kedro run --pipeline exploracion # un solo pipeline
pytest                           # pruebas
ruff check . && ruff format --check .
```

## Pipelines

| Pipeline | Nodos | Salidas principales |
|---|---|---|
| `carga_limpieza` | `generar_reporte_calidad`, `limpiar_ventas`, `construir_ventas_primarias` | `reporte_calidad_datos.json`, `ventas_primarias.parquet` (con el ingreso recalculado) |
| `transformacion` | `construir_tabla_modelo` | `tabla_modelo.parquet`: un cliente por fila, variables de ene–feb y objetivo de mar–abr |
| `exploracion` | `medir_estabilidad`, `evaluar_segmentacion`, `perfilar_regiones`, `perfilar_tiempo`, `buscar_patrones_categoria` y 3 gráficas | JSON y PNG en `data/08_reporting/` |
| `entrenamiento` | `dividir_clientes`, `optimizar_lineal`, `optimizar_gradient_boosting`, `seleccionar_modelo` | Modelos en `data/06_models/`, `intentos_optuna.csv` |
| `evaluacion` | `predecir_prueba`, `calcular_metricas`, `estimar_ganancia`, `explicar_modelo`, `auditar_ciudades`, `puntuar_clientes` y 2 gráficas | `metricas_modelo.json`, `escenarios_ganancia.json`, `importancia_variables.json`, `auditoria_ciudades.csv`, `lista_campana.csv` |
| `segmentacion` | `segmentar_clientes`, `perfilar_segmentos`, `comprobar_variables_grupo` y 2 gráficas | `grupos_clientes.csv`, `modelo_grupos.pkl`, `perfil_segmentos.csv`, `mezcla_categorias_segmento.csv`, `resumen_segmentacion.json`, `comprobacion_variables_grupo.json` |

Parámetros en `conf/base/parameters_*.yml` (limpieza, ventanas de tiempo, exploración, modelo, Optuna, evaluación y segmentación) y datos en `conf/base/catalog.yml`.

## Estructura

```
conf/base/           catálogo y parámetros
conf/muestra/        catálogo que apunta a la muestra (CI)
data/01_raw/muestra/ muestra versionada
docs/                reporte (PDF), decisiones, plan de trabajo, figuras, ERD
notebooks/           exploración (con resultados guardados)
scripts/             descarga del dataset y creación de la muestra
src/valor_clientes/  pipelines y nodos
tests/               pruebas con pytest
```

## Integración continua

`.github/workflows/ci.yml` corre en cada push y pull request: instala dependencias, Ruff (lint y formato), pytest, `kedro run --env muestra` y verifica que existan las salidas.

## Fuentes

Dataset de ventas de supermercado compartido por el curso (7 tablas, enero a mayo de 2018). Herramientas: Kedro, pandas, scikit-learn, Optuna, SciPy y matplotlib.
