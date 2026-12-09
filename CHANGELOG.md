# Registro de cambios

## v1.0 — Entrega final (ACA 3)

### Objetivo 4: inferencia estadística, explicabilidad y recomendaciones
- Cuaderno `04_objetivo4_inferencia_explicabilidad.ipynb` y módulo `src/inferencia.py` (nuevos): prueba de Friedman con corrección de Iman y Davenport, prueba de Nemenyi y diagrama de diferencia crítica (15 modelos y 5 modelos centrales) sobre `results/tables/metricas_por_particion.csv`; contrastes de Wilcoxon con corrección de Holm; intervalos de confianza del 95 % (t en validación, bootstrap de 2.000 remuestreos en prueba, con diferencias pareadas); ablación (Isolation Forest del tablero con 4 variantes y LightGBM con 6, con intervalos) en `results/tables/ablacion.csv`; valores SHAP del Isolation Forest del tablero y de LightGBM, gráficas de dependencia de las tres variables principales, explicación de cuatro solicitudes individuales e importancia por permutación.
- Salidas nuevas: `results/tables/` (friedman_resumen, friedman_rangos, nemenyi_valores_p_*, wilcoxon_holm, ic_prueba, ic_diferencias_prueba, ic_validacion, ablacion, importancia_variables, importancia_shap_vs_permutacion, shap_casos_individuales, modelos_finales_prueba), `docs/figuras/fig_obj4_*`, `results/resultados_obj4.json` y `docs/tablas/tabla_bitacora_decisiones_obj4.csv`.
- `models/model_card.md`: ficha del modelo del tablero (Isolation Forest sin etiquetas) y de LightGBM como contraste.
- `README.md`: entorno de ejecución (versiones), tiempo de ajuste por modelo, cómo regenerar todas las tablas y figuras del informe y cuaderno 04.
- `src/figura_fases.py`: las seis fases figuran como completadas.
- Resultado que se reporta tal como salió: el Isolation Forest del tablero obtuvo un F1 de 0,381 en la prueba, significativamente menor que el del modelo base de valor Z (0,528); DBSCAN lo superó en 0,073 (IC 0,021 a 0,128); las variables derivadas son el factor decisivo de la ablación.
- Informe: nuevo apartado 8.8 (reemplaza al antiguo «Hallazgos del objetivo 1…», cuyo contenido pasó a la discusión y las conclusiones), capítulos Discusión y Conclusiones y trabajo futuro, y anexos M y N.
- Los cuadernos 01 a 03 conservan su sello interno de versión (v0.2 y v0.3); su código y sus resultados no cambiaron, salvo la sección 14.1 del cuaderno 02.

### Incluido desde la rama `main` tras v0.3 (ajustes por la revisión del profesor al ACA 2)

- Ajustes por la revisión del profesor al ACA 2: nueva sección 14.1 del cuaderno 02 (sensibilidad de la comparación a la semilla de la partición 70/30: 30 particiones, con hiperparámetros fijos y reajustados con Optuna para Isolation Forest y DBSCAN); función `evaluar_semilla_particion` en `src/modelado.py`; tablas `robustez_semilla_particion*.csv` y figura `fig_obj2_robustez_particion.png`; el cuaderno 02 pasa a durar unos 60 minutos.
- Tablero de cinco páginas construido en Power BI Desktop con las tablas de `data/dashboard/`; capturas de cada página en `dashboard/capturas/`.
- Validación de totales contra Power BI: `dashboard/Validacion_totales_tablero_PowerBI.xlsx` con los 51 controles; 49 coinciden (al redondeo que muestra el tablero) y 2 no aplican, porque comparan dos archivos de Python entre sí.
- `dashboard/GUIA_POWER_BI.md` (generada por `src/tablero.py`): descripción real de la página de validación, medidas y columnas calculadas que usa (solo sobre `fact_validacion_sintetica`, que no está relacionada con `fact_solicitud`) y estado de la verificación.
- Cuaderno 03: el texto del mapa de calor ahora calcula el porcentaje de marcadas por producto y por región ponderado por solicitudes (de 4,9 % a 20,4 % por producto y de 6,7 % a 8,8 % por región), igual que las páginas 1 y 2 del tablero; antes promediaba las celdas de la matriz (5,2 % a 21,1 % y 8,0 % a 10,7 %). `results/resultados_obj3.json` actualizado.
- Bitácora del objetivo 3: la decisión sobre el `.pbix` queda como adoptada.
- Se agregó `.gitignore` (carpetas de salida, caché de Python y Jupyter y `dashboard/maquetas/`).
- Las maquetas de diseño (`dashboard/maquetas/`) dejan de versionarse: ya no hacen falta con el tablero construido, el diseño final está en `dashboard/capturas/` y las maquetas siguen disponibles en la etiqueta `v0.3`.

## v0.3 — Entrega ACA 2 (objetivos específicos 2 y 3)

### Objetivo 2: modelado, validación y optimización

- Cuaderno `notebooks/02_objetivo2_modelos.ipynb` y módulo `src/modelado.py`: partición 70/30 antes de transformar, `Pipeline` con imputación, logaritmo con signo, escalado, codificación one-hot, desviación frente a pares (solo entrenamiento) y selección por información mutua (conserva el 70 %: 61 de 88 variables).
- Ingeniería de características nueva: variables de calendario, rezagos y ventanas móviles causales por funcionario.
- Batería: modelo base de valor Z, Isolation Forest, DBSCAN y autoencoder (núcleo no supervisado) más base ingenuo, regresión logística (Ridge y Lasso), KNN, SVM, árbol, bosque aleatorio, XGBoost, LightGBM, CatBoost y red neuronal (referencia supervisada).
- Optuna (20 pruebas, TPE, semilla 42, 3 pliegues internos) con el mismo diseño para todos los modelos; validación repetida 5×2; evaluación única en la prueba.
- Ablación en tres niveles (sin variables derivadas, variables del apartado 8.4.3 y conjunto completo), SMOTE frente a pesos de clase, sensibilidad a la contaminación y análisis a nivel de funcionario.
- Respuesta a los comentarios del profesor al ACA 1: desempeño por clase y por tipo de anomalía, por tipo de producto financiero y región, y estabilidad temporal 2020-2026, con predicciones fuera de muestra; F1 de la clase anómala como métrica principal.
- 30 réplicas del generador (semillas 101 a 130) con prueba de Wilcoxon de una cola y corrección de Bonferroni (0,05/3) para H1 y H2; `generar_replica` reproduce el dataset original con la semilla 42.
- Trazabilidad: `results/experiments.csv` (una fila por corrida), `results/tables/metricas_por_particion.csv` y bitácora del objetivo 2 en `docs/tablas/tabla_bitacora_decisiones_obj2.csv`.

### Respuesta del profesor a las dudas del objetivo 2

- Sección 5.1 del cuaderno 02: contraste del `eps` de DBSCAN hallado con Optuna frente al codo del gráfico de k-distancias (sin etiquetas; k = `min_samples` de Optuna y k = 2·d, valor propuesto por Sander et al., 1998, p. 182), figura `docs/figuras/fig_kdistancia_dbscan.png` y tabla `results/tables/dbscan_eps_kdistancia.csv`.
- Sección 10.1: nivel de funcionario con predicciones fuera de muestra (3 pliegues estratificados × 20 repeticiones, referencia de pares y detector sin el funcionario evaluado), tabla `results/tables/resultados_funcionario_fuera_de_muestra.csv` y función `evaluar_funcionario_oof` en `src/modelado.py`.
- Salvedad declarada en la introducción del cuaderno: la búsqueda de hiperparámetros con la etiqueta convierte el flujo en selección de modelos supervisada (débilmente supervisado), con la prueba del 30 % intacta.
- Dos decisiones nuevas en la bitácora.

### Objetivo 3: tablero

- Cuaderno `notebooks/03_objetivo3_tablero.ipynb` y módulo `src/tablero.py`: puntaje de riesgo por solicitud y por funcionario (Isolation Forest sin etiquetas, configuración fijada de antemano), niveles de riesgo del funcionario, explicación con valores SHAP (con comprobación de aditividad), modelo dimensional (5 tablas de hechos, 8 dimensiones y 16 relaciones), 18 indicadores con fórmula y medida DAX, y validación de totales entre la fuente y el tablero (51 controles, uno por cada indicador K01 a K18 además de registros y desgloses).
- Salidas: tablas para Power BI en `data/dashboard/`, guía `dashboard/GUIA_POWER_BI.md`, hoja `dashboard/Validacion_totales_tablero.xlsx` (con columna para los valores de Power BI), tablas en `results/tables_obj3/` y figuras `docs/figuras/fig_obj3_*.png`.
- Las etiquetas sintéticas solo están en `fact_validacion_sintetica`; ninguna tabla operativa las contiene.

### Ajustes de cierre

- Corregido el conteo de variables retenidas por la selección por información mutua: son 61 de 88, no 62. El cuaderno 02 lo calcula y lo exporta a `results/tables/variables_retenidas.csv`; el informe usa ese valor. Las métricas no cambian.
- Cuaderno 02: nueva tabla `results/tables/z_aprobacion_atipicos.csv` con el valor Z de aprobación de los 6 funcionarios atípicos con dos referencias de pares (antes era un cálculo hecho fuera del cuaderno).
- Cuaderno 02: la figura del mejor modelo (`fig_obj2_mejor_modelo.png`) incluye la curva ROC con su AUC-ROC además de la matriz de confusión y la curva de precisión y exhaustividad.
- `src/figura_fases.py`: el diagrama de fases marca las fases de modelado y evaluación como completadas y el despliegue como parcial; figura regenerada en `docs/figuras/fig_8_0_fases_proyecto.png`.
- Los tiempos de ejecución documentados son: cuaderno 01 menos de 1 minuto, cuaderno 02 unos 33 minutos y cuaderno 03 unos 2 minutos (2 núcleos).

### Pendientes de esta versión

- Confirmar la reproducción de los cuadernos 02 y 03 en Google Colab.

### Publicación

- La v0.3 se publicó en GitHub y se fusionó en `main`; las entregas quedaron marcadas con las etiquetas `v0.2` y `v0.3`. Licencias confirmadas: MIT para el código y CC BY 4.0 para los datos.
- Supuestos por confirmar: modelo que alimenta el tablero (Isolation Forest sin etiquetas), variables del apartado 8.4.3 para el puntaje y cortes de los niveles de riesgo. Las medidas DAX se verificaron en Power BI Desktop con la validación de totales (49 de 51 controles coinciden y 2 no aplican).

## v0.2 — Primera entrega formal (objetivo específico 1)

- Generador reproducible del dataset sintético (`src/generar_dataset.py`, semilla 42) con salida idéntica al archivo original (SHA-256 en `data/raw/SHA256SUMS.txt`).
- Cuaderno `notebooks/01_objetivo1_dataset_ETL_EDA_FE.ipynb`: adquisición, ficha, diccionario, ETL con conteos antes y después, EDA univariado y multivariado, ingeniería de características, protocolo de evaluación y bitácora de decisiones.
- Módulo `src/features.py` con las variables derivadas por solicitud y por funcionario.
- Figuras en `docs/figuras/` (incluye el diagrama de fases del proyecto, generado con `src/figura_fases.py`) y tablas en `docs/tablas/`; salidas de datos en `data/processed/`.
