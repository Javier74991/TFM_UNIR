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

## 1. Subir el código a GitHub

1. Descomprimir el ZIP de entrega en una carpeta `TFM_PCB`.
2. El repositorio público del equipo es `Javier74991/TFM_UNIR`. Para publicar una copia independiente, crear un repositorio vacío en GitHub. No inicializar con README si se usa la secuencia siguiente.
3. Desde la carpeta donde están los notebooks y `.gitignore`:

```bash
git init
git add .
git commit -m "Organizar pipeline reproducible de inspección PCB"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/TU_REPOSITORIO.git
git push -u origin main
```

Sustituir `TU_USUARIO` y `TU_REPOSITORIO` por los valores reales. La celda 0 utiliza la URL del repositorio original; cambiarla si se utiliza una copia independiente. También se puede usar GitHub Desktop. No incluir archivos de credenciales, tokens, datos, pesos ni resultados voluminosos. Antes de cada commit, revisar `git status`.

## 2. Ejecutar en Google Colab

Abrir el notebook correspondiente con los enlaces del inicio rápido. La celda 0 clona el repositorio público automáticamente en `/content/TFM_UNIR` si no existe; no modifica un clon existente. Si se actualizó el código en GitHub, iniciar una sesión nueva de Colab para no mezclar versiones. En Jupyter local, iniciar desde la raíz del repositorio.

Cada notebook monta el Drive del usuario y utiliza `MyDrive/TFM_PCB` por defecto. Activar GPU en NB2–NB4. Usar la misma versión de Python, Anomalib, PyTorch, torchvision y el mismo tipo de GPU para comparar latencias. La primera ejecución del NB2 registra la configuración efectiva en `resultados_nb2/firma.json`; utilizar esas versiones exactas en las sesiones siguientes (por ejemplo, modificar la celda de instalación de Anomalib según la versión registrada si ha cambiado).

**Advertencia de espacio:** el TAR oficial completo puede ocupar bastante espacio. Se conservan solo los originales extraídos de PCB1–4, pero el TAR se mantiene para recuperación. Después de verificar la preparación y la integridad, puede archivarse fuera de Drive o borrarse si se acepta descargarlo otra vez en caso de pérdida. No borrar `visa_prepared`, `dataset.json`, `1cls_pcb.csv`, `tipos_defectos.csv`, `particiones` ni `modelos`.

Drive ofrece persistencia, aunque leer muchas imágenes directamente desde él puede ser más lento que un disco local. Si el acceso se convierte en el cuello de botella, copiar temporalmente `visa_prepared` a SSD/local requiere configurar la ruta de datos preparada de forma coherente (no cambiar las rutas de resultados/modelos). Esta entrega prioriza la persistencia y no introduce ese segundo nivel de caché automáticamente.

## 3. Orden de ejecución

| Notebook | Se ejecuta | Reutiliza | Genera |
|---|---|---|---|
| NB1 | Primera vez y cuando cambian los datos | TAR, extracción y preparación completas ya existentes | Dataset validado, inventario, análisis, anotaciones |
| NB2 | Primera vez y combinaciones incompletas | Dataset, recursos preentrenados y modelos/resultados completos | 12 modelos, particiones efectivas, métricas, predicciones |
| NB3 | Primera vez y experimentos pendientes | Dataset, test del NB2, resultados supervisados individuales | 4 ResNet18 y experimentos de defectos no vistos |
| NB4 | Tras NB2 (NB3 no es requisito) | Dataset, particiones y cuatro modelos PatchCore | Umbrales, evaluación, simulación y panel |

NB1 no borra una preparación válida. Si una preparación existente es incompleta, solicita renombrarla antes de regenerarla. NB2 verifica que val y test coincidan entre arquitecturas, y exporta el test realmente empleado, sin listas de nombres escritas a mano. NB3 incorpora val al entrenamiento supervisado como en el original; conserva el test. NB4 mantiene inferencia directa y calibración de umbrales sobre validación. La medición de latencia de estación no se sustituye por las predicciones del NB2, porque mide otro proceso.

### Reanudación

NB2 marca cada modelo como completo solo después de guardar pesos, predicciones, figura y métricas. NB3 guarda los pesos y las predicciones de cada modelo principal y las predicciones de cada experimento en archivos individuales. La carga de imágenes del NB3 se realiza bajo demanda; se omiten experimentos que no excluyen ejemplos o no tienen ambas clases de entrenamiento. Dos experimentos con idéntica selección de entrenamiento reutilizan sus puntuaciones. Si una sesión se interrumpe *dentro* de un entrenamiento, esa combinación puede tener que empezar de nuevo; no se guarda el estado del optimizador a mitad de cada época.

La firma de cada ejecución protege frente a cambios de dataset, configuración o entorno. Para pruebas rápidas, usar una carpeta diferente (`TFM_DATA_ROOT`) para no mezclar resultados. La firma incluye el tipo de GPU para evitar mezclar mediciones de latencia. No ejecutar dos sesiones simultáneamente contra la misma carpeta de resultados.

## 4. Recuperar ejecuciones anteriores (sin repetirlas innecesariamente)

Los notebooks originales guardaban datos y pesos en `/content`, que desaparece al reiniciar Colab. Primero inventariar qué archivos se conservaron. No eliminar la ejecución original ni sobrescribirla.

- Si aún se tiene la sesión del NB1, copiar `raw/`, `spot-diff/` y `visa_prepared/` a la carpeta persistente antes de ejecutar el NB1 adaptado. Este verificará la estructura y publicará los metadatos de datos; no necesita descargar una preparación completa si se conserva el original. Si solo se conservó el ZIP de tablas NB1, no contiene las imágenes originales.
- Para NB2: recuperar `resultados_nb2.zip`, extraerlo a una carpeta externa, y recuperar también `/content/modelos/` si la sesión sigue abierta. El ZIP original solo incluye pesos de la arquitectura ganadora en `mejor_modelo/`. Las predicciones y métricas no permiten reconstruir pesos o bancos de memoria desaparecidos.
- Ejecutar NB1 adaptado antes de recuperar NB2. Con las versiones y GPU originales, utilizar la utilidad `recuperar_nb2.py` desde el repo. Verificar que archivos y pesos proceden de la misma ejecución y que se usó el mismo dataset y configuración; la versión antigua no registra torchvision, por lo que hay que confirmarla manualmente. En Colab, ejecutar mediante `%run` (en el mismo kernel con Drive montado).

```python
# Sustituir las dos rutas por las carpetas reales; --pesos es opcional.
%run recuperar_nb2.py --resultados /content/drive/MyDrive/NB2_antiguo --pesos /content/drive/MyDrive/modelos_antiguos --confirmar-procedencia
```

En local utilizar `python recuperar_nb2.py ...`. El importador comprueba el config original, las etiquetas y nombres del test exportado y la existencia de las salidas. No certifica que los pesos correspondan criptográficamente a las predicciones; esa procedencia debe verificarse. Las combinaciones completas se omiten al ejecutar NB2. PaDiM/EfficientAD sin pesos pueden conservar sus métricas como resultados históricos (marcados como tales); si faltan pesos de PatchCore, sí hay que entrenar esos modelos para ejecutar el NB4. Después ejecutar NB2 para regenerar tablas y config final a partir de las combinaciones recuperadas y completar las pendientes.

- Para NB3: conservar los ZIP y pesos antiguos si existen. Las métricas y predicciones son reutilizables para la memoria si se comprueba que son del mismo test, pero el ZIP original no contiene las curvas de pérdida numéricas ni las marcas individuales necesarias para la nueva caché. No hay migración automática del NB3; si ya está completo y solo interesan sus resultados publicados, se pueden conservar y no es necesario repetirlo. La reanudación individual funciona con esta versión nueva.
- NB4: sus resultados anteriores pueden archivarse. Esta versión utiliza exactamente los pesos recuperados de NB2 y no reentrena; debe calibrar y medir la estación si se quieren resultados correspondientes a esos pesos.

## 5. Alcance y validación

Se conserva el ranking original por AUROC medio de test, identificado como **descriptivo**. No constituye una selección independiente del modelo. El NB4 mantiene PatchCore, como en el prototipo original, y avisa si el ranking favorece a otra arquitectura. La decisión de cambiar arquitectura o reservar un test final independiente debe tomarse como cambio metodológico explícito antes de cerrar la memoria. El NB4 sigue siendo una simulación software, no una instalación conectada a PLC/cámara industrial.

La versión de Anomalib se conserva en el rango original 2.x; la compatibilidad exacta debe verificarse en el entorno real. En local, instalar PyTorch y torchvision para la versión de CUDA correspondiente, y después `pip install -r requirements.txt` y `jupyter lab` (o `jupyter notebook`). Se requiere `git`, `wget` y espacio suficiente. Los notebooks se ejecutan desde la raíz del repo. Los resultados se exportan como ZIP al almacenamiento persistente, sin descarga automática.

Pruebas locales de contratos compartidos:

```bash
python -m unittest discover -s tests -v
```

Se han comprobado estáticamente los cuatro notebooks, y los tests utilizan un dataset sintético para verificar consistencia, exportación de particiones y firmas. **No se ha entrenado con VisA ni probado la carga real de los pesos de PatchCore o la integración CUDA/Colab.** Antes de ejecutar los 12 modelos, hacer una prueba pequeña en una carpeta independiente y verificar la carga del banco de memoria en NB4 con los pesos reales. No publicar resultados no medidos.
