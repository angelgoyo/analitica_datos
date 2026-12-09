# Ficha del modelo (model card)

Versión del código: v1.0 · Semilla: 42 · Cuaderno que reproduce las cifras: `notebooks/04_objetivo4_inferencia_explicabilidad.ipynb` (y `02_objetivo2_modelos.ipynb`, `03_objetivo3_tablero.ipynb`).

Esta ficha describe el modelo que alimenta el tablero del proyecto, un Isolation Forest sin etiquetas, y el modelo supervisado LightGBM, que se usa solo como referencia de contraste. Las cifras salen de los archivos de `results/tables/` y de `results/resultados_obj4.json`.

## 1. Detalles del modelo

| | Modelo del tablero | Modelo de contraste |
|---|---|---|
| Algoritmo | Isolation Forest (`sklearn.ensemble.IsolationForest`), sin etiquetas | LightGBM (`lightgbm.LGBMClassifier`), supervisado |
| Papel | Genera el puntaje de riesgo del tablero y ordena las solicitudes para revisión | Techo de referencia; no se propone para el monitoreo real |
| Configuración | 200 árboles, 256 muestras por árbol, todas las variables; fijada antes de ver los resultados | Hiperparámetros de Optuna (216 árboles, 64 hojas, tasa de aprendizaje 0,0967, `scale_pos_weight` 6,75) y selección del 70 % de las variables por información mutua |
| Entrada | 25 variables del apartado 8.4.3 del informe (razones financieras, comparaciones con pares y con el historial del funcionario, y variables de la solicitud) | Conjunto completo de variables de la solicitud |
| Entrenamiento | 6.650 solicitudes de entrenamiento (partición 70/30 estratificada, semilla 42), sin etiquetas | Las mismas 6.650 solicitudes, con la etiqueta `es_anomalia` |
| Salida | Puntaje de anomalía de 0 a 100 y marca de riesgo si supera el cuantil 92,5 % del entrenamiento | Probabilidad de anomalía |
| Tiempo de ajuste | menos de 1 s (una partición) | unos 2 s (una partición) |

## 2. Uso previsto

- **Uso previsto:** priorizar la revisión de solicitudes de crédito y de funcionarios con comportamiento atípico por parte de control interno y auditoría forense, con una explicación SHAP de cada alerta. Una alerta es una señal que debe ser revisada, no una prueba de fraude.
- **Usuarios previstos:** analistas de control interno y de auditoría forense de entidades financieras.
- **Fuera de alcance:** tomar decisiones sobre personas sin revisión humana; sancionar o desvincular funcionarios a partir del puntaje; estimar el riesgo crediticio de un solicitante; usar el modelo con datos reales sin validarlo antes en la entidad.

## 3. Datos

Conjunto sintético de 9.500 solicitudes de crédito, 220 funcionarios y 37 variables de entrada, del 1 de enero de 2020 al 29 de junio de 2026, con 7,97 % de solicitudes anómalas de tres tipos inyectados (monto desproporcionado frente al ingreso, aprobación atípica del funcionario y tiempo de respuesta excesivo) y 6 funcionarios atípicos. No contiene datos personales. Las etiquetas se usan solo para evaluar, y en LightGBM y en la elección de hiperparámetros de otros modelos. Detalle en `data/raw/` y en el apartado 8.3 del informe.

## 4. Desempeño

F1 de la clase anómala en el conjunto de prueba (2.850 solicitudes, 227 anómalas), con intervalo de confianza del 95 % por bootstrap (2.000 remuestreos):

| Modelo | F1 prueba (IC 95 %) | Diferencia con el modelo base (IC 95 %) |
|---|---|---|
| Modelo base: valor Z ≥ 3 | 0,528 (0,483 a 0,570) | — |
| Isolation Forest del tablero | 0,381 (0,324 a 0,436) | −0,147 (−0,209 a −0,089) |
| DBSCAN | 0,600 (0,543 a 0,656) | +0,073 (+0,021 a +0,128) |
| LightGBM (contraste) | 0,928 (0,901 a 0,952) | +0,400 (+0,356 a +0,446) |

El modelo del tablero tiene precision de 0,375 y recall de 0,388 en la prueba (88 anomalías reales entre 235 solicitudes marcadas). Es significativamente peor que el modelo base de valor Z y sirve para priorizar, no como clasificador. Las comparaciones entre los 15 modelos de la batería (Friedman, Nemenyi, Wilcoxon con corrección de Holm) están en `results/tables/friedman_*.csv`, `nemenyi_*.csv` y `wilcoxon_holm.csv`.

Ablación (F1 en validación, 10 particiones): sin las variables derivadas, el Isolation Forest cae de 0,405 a 0,242 y LightGBM de 0,933 a 0,704. Los demás componentes de LightGBM (selección, balanceo, optimización) aportan poco o nada (`results/tables/ablacion.csv`).

## 5. Explicabilidad

Valores SHAP exactos para árboles (`shap.TreeExplainer`); en el Isolation Forest, la contribución al riesgo es el valor SHAP del puntaje con el signo invertido, y la suma de las contribuciones reproduce el puntaje con un error de 10⁻¹³. Las variables con mayor contribución media al riesgo en las solicitudes marcadas son el monto frente al historial del propio funcionario, la cuota sobre la capacidad residual, la cuota sobre el ingreso, el ingreso menos los gastos y el monto sobre el ingreso. En LightGBM, los días de respuesta del funcionario, el monto y la tasa de aprobación frente a los pares. La importancia por permutación se calcula también y difiere de SHAP donde las variables están correlacionadas (`results/tables/importancia_variables.csv`, `importancia_shap_vs_permutacion.csv`). Explicaciones por caso: `results/tables/shap_casos_individuales.csv`.

## 6. Consideraciones éticas, legales y sesgos

- Las variables personales del solicitante (edad, antigüedad laboral, gastos) pueden aparecer entre las que más contribuyen a una alerta; deben revisarse periódicamente para evitar que el modelo marque por atributos personales.
- Si se aplicara con datos reales, el tratamiento de datos personales debe cumplir la Ley 1581 de 2012 y las políticas de la entidad.
- El modelo detecta perfiles inusuales, no fraude: parte de las alertas son riesgos de crédito (por ejemplo, un solicitante con capacidad de pago residual casi nula).
- Debe existir revisión humana de cada alerta y un procedimiento para que el funcionario señalado pueda explicar su actuación.

## 7. Limitaciones

- Datos sintéticos con anomalías inyectadas de forma extrema; el desempeño real puede ser menor.
- Solo 6 funcionarios atípicos; las métricas por funcionario son inestables.
- Los valores p de las 10 particiones de validación cruzada repetida son indicativos, porque las particiones no son independientes.
- La ventaja de DBSCAN depende de haber elegido su parámetro `eps` con la etiqueta.
- No se probó el modelo con usuarios de control interno ni con datos reales, y no se puso en producción.

## 8. Reproducción

`pip install -r requirements.txt` y ejecutar en orden los cuadernos 01 a 04 (instrucciones y tiempos en el `README.md`). El cuaderno 04 comprueba que los modelos finales reproduzcan las cifras del cuaderno 02.

## 9. Citación y licencias

Código: licencia MIT. Datos sintéticos: CC BY 4.0. Autores: Ángel Antonio Rodríguez Goyo, Julio Cesar Sánchez Jiménez y Gladys Dalexa Picón Solano; tutor: Andrés Felipe Solís Pino. Especialización en Analítica de Datos, CUN.
