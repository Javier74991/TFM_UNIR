# TFM · Detección de defectos en PCB mediante visión artificial

Máster de Formación Permanente en Inteligencia Artificial en Procesos Industriales y de Manufactura — UNIR.

Proyecto de investigación con VisA PCB1–PCB4: comparación de PaDiM, PatchCore, EfficientAD y ResNet18, y prototipo de inspección con PatchCore. Esta versión conserva las arquitecturas y los hiperparámetros originales, pero separa el código del almacenamiento persistente para evitar repetir descargas, preparación y entrenamientos terminados.

## Inicio rápido (evaluación y reproducción)

Cualquier persona puede reproducir los experimentos con su propia cuenta de Google. No se requiere acceso al Drive de los autores, ni conocer su correo. Abrir los siguientes notebooks **en orden** y seleccionar **Entorno de ejecución → Ejecutar todo**. Antes de NB2–NB4, seleccionar un entorno con GPU.

| Notebook | Entorno | Abrir |
|---|---|---|
| NB1 | CPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Javier74991/TFM_UNIR/blob/main/NB1_Datos_VisA_PCB.ipynb) |
| NB2 | GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Javier74991/TFM_UNIR/blob/main/NB2_Modelos_Anomalias.ipynb) |
| NB3 | GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Javier74991/TFM_UNIR/blob/main/NB3_Clasificador_Supervisado.ipynb) |
| NB4 | GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Javier74991/TFM_UNIR/blob/main/NB4_Prototipo_Inspeccion.ipynb) |

Autorizar Google Drive cuando Colab lo solicite. La carpeta `MyDrive/TFM_PCB` se crea automáticamente. Cada usuario conserva sus propios datos, modelos y resultados entre sesiones. NB2 reutiliza NB1; NB3 reutiliza NB1 y las particiones de NB2; NB4 reutiliza NB1, las particiones y los modelos PatchCore de NB2. No es necesario añadir celdas, copiar archivos ni compartir una carpeta personal. Si se interrumpe una ejecución, volver a abrir el notebook correspondiente y ejecutar todas las celdas; se reutilizan las combinaciones completas compatibles.

Se necesita conexión a Internet, espacio suficiente en Drive y acceso a GPU para los entrenamientos. Mantener el mismo tipo de GPU y las versiones de las librerías para reanudar los experimentos; las firmas rechazan configuraciones distintas. Un entrenamiento interrumpido a mitad puede necesitar repetirse. El tiempo total depende del entorno y las cuotas de Colab. No ejecutar dos sesiones simultáneamente sobre los mismos resultados.

## Estructura del repositorio

```text
TFM_PCB/
├── NB1_Datos_VisA_PCB.ipynb
├── NB2_Modelos_Anomalias.ipynb
├── NB3_Clasificador_Supervisado.ipynb
├── NB4_Prototipo_Inspeccion.ipynb
├── tfm_common.py             # configuración, datos, particiones, modelos y caché
├── recuperar_nb2.py         # importación controlada de resultados originales
├── requirements.txt
├── tests/test_common.py
├── .gitignore
└── README.md
```

GitHub contiene el código, no los datos ni los pesos. En Colab el almacenamiento persistente por defecto es `MyDrive/TFM_PCB`. En local es `artifacts/` (ignorado por Git). Se puede configurar otra carpeta con la variable de entorno `TFM_DATA_ROOT` **antes de ejecutar cualquier notebook**.

```text
TFM_PCB/ (almacenamiento de artefactos, distinto del repo de código)
├── raw/                     # TAR de VisA y originales de PCB1–4
├── spot-diff/                # script y split oficial de Amazon
├── visa_prepared/            # imágenes y máscaras preparadas
├── dataset.json             # identificador del inventario
├── 1cls_pcb.csv
├── tipos_defectos.csv
├── particiones/pcb{1..4}.csv # particiones reales exportadas por NB2
├── modelos/                 # pesos y bancos de memoria
├── cache/                   # recursos preentrenados e Imagenette
├── runs/                    # ejecuciones de Anomalib
└── resultados_nb{1..4}/     # tablas, gráficas, predicciones y marcas de ejecución
```

No se publica VisA ni se redistribuyen sus imágenes. Dataset y script originales: [Amazon VisA / spot-diff](https://github.com/amazon-science/spot-diff). Revisar las licencias y derechos de los componentes antes de publicar resultados visuales o pesos.
