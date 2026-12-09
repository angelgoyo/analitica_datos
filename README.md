# Detección de comportamientos atípicos de funcionarios en la aprobación de créditos

Código y datos del proyecto de grado **«Modelo analítico para la detección de comportamientos atípicos de funcionarios en la aprobación de créditos del sector financiero privado colombiano»** (Especialización en Analítica de Datos, CUN).

**Autores:** Ángel Antonio Rodríguez Goyo, Julio Cesar Sánchez Jiménez y Gladys Dalexa Picón Solano. **Tutor:** Andrés Felipe Solís Pino.  
**Versión:** v1.0, entrega final (ACA 3), que integra los cuatro objetivos específicos. Las entregas anteriores quedaron en v0.2 (ACA 1, objetivo 1) y v0.3 (ACA 2, objetivos 2 y 3).

## Estado por objetivo

| Objetivo específico | Cuaderno | Apartado del informe | Estado |
|---|---|---|---|
| 1. Dataset sintético, ETL, EDA e ingeniería de características | `01_objetivo1_dataset_ETL_EDA_FE.ipynb` | 8.1 a 8.4 | Entregado en v0.2 |
| 2. Modelado, validación y optimización | `02_objetivo2_modelos.ipynb` | 8.5 y 8.6 | Completo en v0.3 |
| 3. Tablero: puntaje, SHAP, modelo dimensional, indicadores y validación de totales | `03_objetivo3_tablero.ipynb` | 8.7 | Completo: código, tablero construido en Power BI Desktop (capturas en `dashboard/capturas/`) y validación de totales contra Power BI (49 de 51 controles coinciden; 2 no aplican) |
| 4. Inferencia estadística, explicabilidad y recomendaciones | `04_objetivo4_inferencia_explicabilidad.ipynb` | 8.8 y capítulos 9 y 10 | Completo en v1.0 |

## Contenido

```
├── notebooks/01_objetivo1_dataset_ETL_EDA_FE.ipynb   # objetivo 1: dataset, ETL, EDA e ingeniería de características
├── notebooks/02_objetivo2_modelos.ipynb              # objetivo 2: modelos, validación 5×2, Optuna, ablación, desglose por tipo/segmento/año y 30 réplicas (se ejecuta de principio a fin)
├── notebooks/03_objetivo3_tablero.ipynb              # objetivo 3: puntaje, explicación SHAP, modelo dimensional, indicadores y validación de totales
├── notebooks/04_objetivo4_inferencia_explicabilidad.ipynb  # objetivo 4: Friedman, Nemenyi, Wilcoxon-Holm, intervalos bootstrap, ablación, SHAP y permutación
├── models/model_card.md                              # ficha del modelo del tablero (Isolation Forest) y de LightGBM como contraste
├── src/
│   ├── generar_dataset.py       # generador del dataset sintético (semilla 42)
│   ├── features.py              # variables derivadas por solicitud y por funcionario
│   ├── modelado.py              # Pipeline, detectores, batería de modelos, Optuna y validación repetida
│   ├── tablero.py               # puntaje de riesgo, SHAP, modelo dimensional, KPIs y validación de totales (objetivo 3)
│   ├── inferencia.py            # pruebas de Friedman, Nemenyi y Wilcoxon-Holm, bootstrap, ablación, permutación y diagrama de diferencia crítica (objetivo 4)
│   └── figura_fases.py          # diagrama de las seis fases del proyecto
├── data/
│   ├── raw/                     # dataset original + SHA256SUMS.txt + adquisicion.json
│   ├── processed/               # datos limpios, matrices de características y etiquetas separadas
│   └── dashboard/               # tablas de hechos y dimensiones que se cargan en Power BI
├── docs/figuras/                # figuras generadas por los cuadernos (PNG)
├── docs/tablas/                 # tablas generadas por los cuadernos (CSV), incluidas las bitácoras de decisiones
├── results/resultados_obj1.json # cifras e interpretaciones del cuaderno 01
├── results/resultados_obj2.json # cifras e interpretaciones del cuaderno 02
├── results/resultados_obj3.json # cifras e interpretaciones del cuaderno 03
├── results/resultados_obj4.json # cifras e interpretaciones del cuaderno 04
├── results/tables/              # tablas de resultados de los objetivos 2 y 4 (métricas por partición, Optuna, réplicas, Wilcoxon, Friedman, intervalos, ablación.csv, importancia de variables, etc.)
├── results/tables_obj3/         # tablas de resultados del objetivo 3 (indicadores, relaciones, SHAP, validación)
├── results/experiments.csv      # una fila por corrida (modelo, hiperparámetros, métricas, semilla, versión)
├── dashboard/                   # guía de Power BI, capturas del tablero y hojas de validación de totales
├── requirements.txt · LICENSE · DATA_LICENSE · CHANGELOG.md
```

Las cifras que aparecen en el informe salen de los archivos de `results/` y de `docs/tablas/`; el informe no contiene valores escritos a mano. Cada tabla o figura del informe cita en su nota el cuaderno y la sección que la genera.

## Cómo reproducirlo en Google Colab

Los cuadernos se ejecutan en este orden. Cada uno clona este repositorio por sí mismo, instala lo que le falta y termina con el mensaje «Todas las comprobaciones pasaron.».

| Cuaderno | Colab | Tiempo aproximado |
|---|---|---|
| 01 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/angelgoyo/analitica_datos/blob/main/notebooks/01_objetivo1_dataset_ETL_EDA_FE.ipynb) | menos de 1 minuto |
| 02 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/angelgoyo/analitica_datos/blob/main/notebooks/02_objetivo2_modelos.ipynb) | unos 60 minutos con 2 núcleos |
| 03 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/angelgoyo/analitica_datos/blob/main/notebooks/03_objetivo3_tablero.ipynb) | unos 2 minutos |
| 04 | [![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/angelgoyo/analitica_datos/blob/main/notebooks/04_objetivo4_inferencia_explicabilidad.ipynb) | unos 4 minutos con 2 núcleos |

1. Se abre el cuaderno con el botón de la tabla y se usa el menú **Entorno de ejecución → Ejecutar todo**.
2. **Cuaderno 01.** Al final debe aparecer «Todas las comprobaciones pasaron.» y, en la celda que regenera el dataset, «Coincide con el original: True». Regenera `data/processed/`, `docs/figuras/`, `docs/tablas/` y `results/resultados_obj1.json`.
3. **Cuaderno 02.** Instala Optuna, XGBoost, LightGBM, CatBoost e imbalanced-learn. La mayor parte del tiempo corresponde a la optimización con Optuna; las 30 réplicas del generador agregan unos 2 a 3 minutos y la prueba de robustez frente a la semilla de la partición (sección 14.1, 30 particiones con Optuna repetida para dos modelos), unos 25 minutos. Deja las tablas en `results/tables/`, las figuras en `docs/figuras/` y el registro de corridas en `results/experiments.csv`.
4. **Cuaderno 03.** Instala `shap` y `openpyxl`. Deja las tablas para Power BI en `data/dashboard/`, los resultados en `results/tables_obj3/`, la hoja `dashboard/Validacion_totales_tablero.xlsx` y la guía `dashboard/GUIA_POWER_BI.md`. El tablero se construye en Power BI Desktop con esas tablas; las capturas de sus cinco páginas están en `dashboard/capturas/` y la validación de totales diligenciada con los valores de Power BI, en `dashboard/Validacion_totales_tablero_PowerBI.xlsx` (esta hoja no se sobrescribe al volver a ejecutar el cuaderno).
5. **Cuaderno 04.** Requiere haber ejecutado antes el 02 (lee `results/tables/metricas_por_particion.csv` y `results/resultados_obj2.json`, y comprueba que la partición y los modelos finales reproduzcan sus cifras). Calcula las pruebas de Friedman, Nemenyi y Wilcoxon con corrección de Holm, los intervalos de confianza bootstrap (2.000 remuestreos), la ablación, los valores SHAP del Isolation Forest del tablero y de LightGBM y la importancia por permutación. Deja las tablas en `results/tables/`, las figuras `fig_obj4_*` en `docs/figuras/` y las cifras en `results/resultados_obj4.json`.
6. Para descargar los resultados: panel de archivos de Colab → carpeta `proyecto` → clic derecho → Descargar.

## Cómo reproducirlo en un equipo local

```bash
git clone https://github.com/angelgoyo/analitica_datos.git && cd analitica_datos
python -m venv .venv && source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/01_objetivo1_dataset_ETL_EDA_FE.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 notebooks/02_objetivo2_modelos.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/03_objetivo3_tablero.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/04_objetivo4_inferencia_explicabilidad.ipynb
```

## Entorno de ejecución y tiempos

**Entorno en que se generaron las cifras del informe:** Python 3.13.18 en Linux, 2 núcleos de CPU y sin GPU. Versiones de las bibliotecas: numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, seaborn 0.13.2, shap 0.54.1, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, optuna 5.0.0, imbalanced-learn 0.14.2, openpyxl 3.1.5. `requirements.txt` fija las versiones mínimas con que el código funciona; con otras versiones mayores las métricas pueden diferir en los últimos decimales.

**Google Colab:** los cuadernos se probaron en el entorno anterior; el tipo de máquina de Colab con que se ejecutaron (CPU estándar, sin GPU) se registra en el informe, apartado 8.3.1. Ningún cuaderno necesita GPU.

**Tiempo de ajuste por modelo** (cuaderno 02, una partición de entrenamiento de 6.650 solicitudes, y búsqueda de hiperparámetros con Optuna de 20 pruebas por modelo; fuente: `results/tables/resumen_modelos.csv` y `results/tables/optuna_mejores_valores.csv`):

| Modelo | Ajuste final (s) | Búsqueda con Optuna (s) |
|---|---|---|
| Modelo base: valor Z ≥ 3 | 0,03 | — |
| Isolation Forest | 0,52 | 31,8 |
| DBSCAN | 0,09 | 9,2 |
| Autoencoder | 1,35 | 91,2 |
| Base ingenuo (clase mayoritaria) | 0,05 | — |
| Regresión logística (Ridge) | 1,49 | 71,3 |
| Regresión logística (Lasso) | 4,42 | 161,6 |
| K vecinos más cercanos | 1,42 | 80,4 |
| Máquina de soporte vectorial (RBF) | 1,64 | 118,0 |
| Árbol de decisión | 1,49 | 72,3 |
| Bosque aleatorio | 3,03 | 149,6 |
| XGBoost | 1,76 | 92,4 |
| LightGBM | 1,86 | 96,3 |
| CatBoost | 2,27 | 128,0 |
| Red neuronal (MLP) | 1,54 | 83,2 |

Los tiempos son indicativos y varían con el equipo. El cuaderno 02 completo toma unos 60 minutos; el 04, unos 4.

## Cómo regenerar las tablas y figuras del informe

| Parte del informe | Se genera con | Salidas |
|---|---|---|
| 8.1 a 8.4 (dataset, ETL, EDA, variables) | Cuaderno 01 | `data/processed/`, `docs/figuras/`, `docs/tablas/`, `results/resultados_obj1.json` |
| 8.5 y 8.6 (modelos, validación, hipótesis, robustez) y Anexos E a I | Cuaderno 02 | `results/tables/`, `results/experiments.csv`, `results/resultados_obj2.json`, `docs/figuras/fig_obj2_*` |
| 8.7 (tablero) y Anexos J y K | Cuaderno 03 | `results/tables_obj3/`, `data/dashboard/`, `docs/figuras/fig_obj3_*`, `results/resultados_obj3.json` |
| 8.8 (inferencia, explicabilidad) y Anexos M y N | Cuaderno 04 | `results/tables/` (friedman_*, nemenyi_*, wilcoxon_holm, ic_*, ablacion, importancia_*, shap_casos_individuales), `docs/figuras/fig_obj4_*`, `results/resultados_obj4.json` |
| Anexo L (bitácora de decisiones) | Los cuatro cuadernos | `docs/tablas/tabla_bitacora_decisiones*.csv` |
| Diagrama de fases (apartado 8) | `python src/figura_fases.py docs/figuras/fig_8_0_fases_proyecto.png` | `docs/figuras/fig_8_0_fases_proyecto.png` |

Todas las cifras del documento coinciden con estos archivos; el informe las toma de ellos y no las escribe a mano.

## Verificación de reproducibilidad

- El dataset se regenera con `python src/generar_dataset.py --salida data/raw` y debe producir un archivo con la misma huella SHA-256 que figura en `data/raw/SHA256SUMS.txt`.
- El cuaderno 01 comprueba esa huella al comenzar y se detiene si no coincide.
- `results/resultados_obj1.json` guarda la huella SHA-256 de cada archivo de `data/processed/`; dos ejecuciones deben dar las mismas huellas.
- Todas las semillas están fijadas (42 para el dataset y los modelos; 101 a 130 para las 30 réplicas del generador). Con las mismas versiones de las bibliotecas (`requirements.txt`), las métricas del cuaderno 02 se repiten; los tiempos de ejecución sí varían entre equipos.
- El cuaderno 04 comprueba que la partición y los seis modelos finales reproduzcan las cifras del cuaderno 02 y que los valores SHAP del Isolation Forest sumen el puntaje (error menor que 10⁻¹²).
- Los cuadernos 02 y 03 contienen comprobaciones propias (por ejemplo, que la fila de Optuna del contraste de k-distancias coincida con la evaluación final, la aditividad de los valores SHAP y las 27 pruebas de integridad del modelo dimensional) y se detienen si alguna falla.

## Datos

El dataset es **sintético** (9.500 solicitudes, 220 funcionarios simulados, 2020-01-01 a 2026-06-29, 7,97 % de registros anómalos). No contiene datos personales. Las etiquetas `es_anomalia` y `tipo_anomalia` se separan de los datos de entrada y se reservan para evaluar los modelos; en el modelo dimensional solo están en `fact_validacion_sintetica`. El diccionario de datos y la ficha del dataset están en `docs/tablas/`.

## Alcance y salvedades

- El modelo del tablero (Isolation Forest sin etiquetas) obtuvo un F1 de 0,381 en la prueba, menor que el del modelo base de valor Z (0,528); sirve para priorizar la revisión, no como clasificador. La ficha del modelo está en `models/model_card.md`.
- Los resultados son evidencia dentro del escenario sintético y no una prueba de desempeño sobre datos reales.
- La búsqueda de hiperparámetros con Optuna usa la etiqueta en validación, de modo que el flujo es una selección de modelos supervisada; el conjunto de prueba (30 %) permanece intacto. El informe lo declara.
- Los tipos de anomalía inyectada se interpretan como aproximaciones a conductas de elusión de controles y colusión, no como réplicas de casos documentados.

## Licencias

Código: licencia MIT (`LICENSE`). Datos sintéticos: Creative Commons Atribución 4.0 Internacional, CC BY 4.0 (`DATA_LICENSE`).

## Versiones

Las entregas están marcadas con etiquetas de Git: `v0.2` (ACA 1, objetivo 1), `v0.3` (ACA 2, objetivos 2 y 3) y `v1.0` (ACA 3, entrega final con los cuatro objetivos). Los cuadernos 01 a 03 conservan el sello interno de la versión con que se ejecutaron por última vez (v0.2 y v0.3); su código y sus resultados no cambiaron en v1.0, salvo la sección 14.1 del cuaderno 02 (robustez frente a la partición), agregada después de v0.3. La rama `main` contiene la última versión.
