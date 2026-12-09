# Autoverificación de buenas prácticas de reporte

Lista de 32 puntos en 8 módulos, construida para revisar el informe final y el repositorio (v1.0) frente a las prácticas habituales de reporte en proyectos con aprendizaje automático. **Nota:** es una lista propia; conviene contrastarla con la lista de la guía de la asignatura (prompt R13) y completar lo que esa lista agregue. Estado: Cumple, Parcial, Pendiente o No aplica.

| N.º | Módulo | Punto | Estado | Dónde está |
|---|---|---|---|---|
| 1 | Objetivo y alcance | Pregunta de investigación y objetivos específicos declarados | Cumple | Capítulos 2 y 3; capítulo 10 |
| 2 | Objetivo y alcance | Población o dominio al que se aplican las conclusiones | Cumple | Apartado 7.2; apartado 9.3 |
| 3 | Objetivo y alcance | Uso previsto y usos fuera de alcance del modelo | Cumple | Apartado 8.8.3; `models/model_card.md` |
| 4 | Objetivo y alcance | Hipótesis y criterios de decisión fijados antes de modelar | Cumple | Apartados 7.3 y 7.11 |
| 5 | Reproducibilidad | Código público con licencia | Cumple | Repositorio; licencia MIT |
| 6 | Reproducibilidad | Versión etiquetada del código | Pendiente | Crear la etiqueta `v1.0` en GitHub al publicar |
| 7 | Reproducibilidad | Entorno: versión de Python, bibliotecas y tipo de máquina | Parcial | `README.md`; apartado 8.3.1; falta registrar el tipo de máquina de Colab |
| 8 | Reproducibilidad | Semillas aleatorias fijadas | Cumple | Semilla 42; réplicas 101 a 130 |
| 9 | Reproducibilidad | Instrucciones para regenerar tablas y figuras | Cumple | `README.md`, sección «Cómo regenerar las tablas y figuras del informe» |
| 10 | Datos | Origen y proceso de generación de los datos | Cumple | Apartado 8.3.1; Anexo A; `src/generar_dataset.py` |
| 11 | Datos | Disponibilidad de datos, licencia y huella de integridad | Cumple | `data/raw/SHA256SUMS.txt`; CC BY 4.0. Sin DOI |
| 12 | Datos | Diccionario de datos y variable de interés | Cumple | Apartados 8.3.2 y 8.3.3 |
| 13 | Datos | Calidad de los datos, valores faltantes y limpieza | Cumple | Apartados 8.4.1 y 8.4.2 |
| 14 | Datos | Desbalance de clases declarado y tratado | Cumple | Apartados 8.3.3 y 8.5.3; Anexo I |
| 15 | Preprocesamiento | Transformaciones ajustadas solo con el entrenamiento, dentro del Pipeline | Cumple | Apartado 8.5.1 |
| 16 | Preprocesamiento | Variables excluidas y motivo | Cumple | Anexo E |
| 17 | Preprocesamiento | Ingeniería de variables documentada con fórmula y justificación | Cumple | Apartado 8.4.3; Anexo E |
| 18 | Modelado | Modelos elegidos y justificación | Cumple | Apartado 8.5.3; Anexo G |
| 19 | Modelado | Línea base de comparación | Cumple | Apartado 8.5.2; modelo ingenuo |
| 20 | Modelado | Hiperparámetros y espacio de búsqueda | Cumple | Anexo H |
| 21 | Modelado | Presupuesto de búsqueda y uso de etiquetas en la validación declarados | Cumple | Apartados 8.5.3 y 8.6.4 |
| 22 | Modelado | Tiempo de cómputo por modelo | Cumple | Anexo G; `README.md` |
| 23 | Fuga de datos | Partición antes de ajustar cualquier paso | Cumple | Apartado 8.5.1 |
| 24 | Fuga de datos | Etiquetas fuera de las variables de entrada | Cumple | Anexo E |
| 25 | Fuga de datos | Variables temporales o de pares calculadas de forma causal o solo con el entrenamiento | Cumple | Apartado 8.4.3 |
| 26 | Fuga de datos | Posible fuga entre niveles (solicitud y funcionario) declarada y acotada | Cumple | Apartados 8.6.4 y 9.3 |
| 27 | Métricas e incertidumbre | Métricas adecuadas al desbalance (F1, AUC-PR, MCC) | Cumple | Apartado 8.6.1 |
| 28 | Métricas e incertidumbre | Intervalos de confianza de las métricas | Cumple | Apartado 8.8.1 |
| 29 | Métricas e incertidumbre | Pruebas estadísticas con corrección por comparaciones múltiples | Cumple | Apartado 8.8.1; Anexo M |
| 30 | Métricas e incertidumbre | Desempeño por subgrupos (tipo de anomalía, producto, región, año) | Cumple | Apartado 8.6.1 |
| 31 | Generalización | Limitaciones y amenazas a la validez | Cumple | Apartado 9.3 |
| 32 | Generalización | Validación con datos reales o externos | No aplica | Fuera de alcance; se declara como trabajo futuro (apartado 10.2) |

Pendientes antes de entregar: crear la etiqueta `v1.0` (punto 6), registrar el tipo de máquina de Colab (punto 7) y completar la declaración de uso de IA con la redacción acordada con el profesor.
