# Simulación computacional del proceso de apoptosis

Códigos, datos, modelos entrenados y resultados de la tesis de maestría:

> **Simulación computacional del proceso de apoptosis: de experimentos estocásticos a modelos predictivos y generativos**
> Jorge Alejandro German Serra. Tutora: Dra. Nelia López Marín.
> Máster en Ciencias Físicas, Facultad de Física, Universidad de La Habana, 2026.

Este archivo explica **dónde está cada cosa**. Los pasos para **volver a generar cada resultado** (y para cambiar las constantes cinéticas o las reacciones del modelo) están en [`REPRODUCIR.md`](REPRODUCIR.md).

---

## Archivos en Google Drive

Algunas carpetas tienen demasiados archivos o pesan demasiado para GitHub. Están **comprimidas en Google Drive**:

**https://drive.google.com/drive/folders/19Bu9mkkjeIAye3_2FgUHlNkgV60AGEEk?usp=sharing**

| Carpeta o archivo (ruta dentro del repositorio) | Qué contiene |
|---|---|
| `1-Sensibility Results/1.1-Data Set/` | Simulador de Gillespie del barrido (`main.cpp`, scripts `.sh`, K/M/X) y las simulaciones crudas (unos 240000 archivos) |
| `2-SVM Results/2.1-Data Set/` | Simulador del conjunto de combinaciones, código de etiquetado y datos de la SVM (conjunto aleatorio y de combinaciones, unos 475000 archivos) |
| `3-Combination for ind or inh of Apoptosis/3.2-Results/` | Resultados de la búsqueda con la SVM y tablas de candidatas del Anexo A (CSV de unos 700 MB por carpeta) |
| `4-…/Results/Datasets/SIMS1000_noSubSample.npz` | Conjunto de datos del CNSF con η = 1 (459.6 MB) |

**Cómo usarlos.** Descarga cada archivo comprimido y descomprímelo **en la misma ruta** que indica la tabla, dentro de tu copia del repositorio. Así todas las rutas que aparecen en este archivo y en [`REPRODUCIR.md`](REPRODUCIR.md) funcionan sin cambios. Sin estas carpetas se pueden consultar los notebooks, los modelos entrenados y las figuras, pero no repetir las simulaciones ni reentrenar la SVM.

---

## Contenido

0. [Archivos en Google Drive](#archivos-en-google-drive)
1. [Qué hay en el repositorio](#qué-hay-en-el-repositorio)
2. [Flujo de trabajo](#flujo-de-trabajo)
3. [El modelo: archivos K, M y X](#el-modelo-archivos-k-m-y-x)
4. [Carpeta 1: análisis de sensibilidad (capítulo 1)](#carpeta-1-análisis-de-sensibilidad-capítulo-1)
5. [Carpeta 2: SVM (capítulo 2)](#carpeta-2-svm-capítulo-2)
6. [Carpeta 3: búsqueda y validación de combinaciones (capítulo 2 y anexo A)](#carpeta-3-búsqueda-y-validación-de-combinaciones-capítulo-2-y-anexo-a)
7. [Carpeta 4: modelo generativo CNSF (capítulo 3)](#carpeta-4-modelo-generativo-cnsf-capítulo-3)
8. [Formato de los archivos binarios](#formato-de-los-archivos-binarios)
9. [De dónde sale cada figura de la tesis](#de-dónde-sale-cada-figura-de-la-tesis)
10. [Archivos auxiliares](#archivos-auxiliares)
11. [Lo que no está en el repositorio](#lo-que-no-está-en-el-repositorio)
12. [Archivos grandes](#archivos-grandes)
13. [Software necesario](#software-necesario)

---

## Qué hay en el repositorio

| Carpeta | Capítulo de la tesis | Contenido |
|---|---|---|
| `1-Sensibility Results/` | Cap. 1. La apoptosis y su modelación estocástica | Simulador de Gillespie (C++), conjunto de barrido (12 moléculas × 1000 valores × 10 réplicas), notebook del análisis de sensibilidad y sus figuras y tablas. |
| `2-SVM Results/` | Cap. 2. Aprendizaje automático como sustituto de las simulaciones de Gillespie | Conjunto aleatorio y conjunto de combinaciones, código que los genera y los etiqueta, notebook de entrenamiento de la SVM, modelo entrenado y figuras. |
| `3-Combination for ind or inh of Apoptosis/` | Cap. 2 (secciones de combinaciones y validación) y Anexo A | Búsqueda con la SVM de combinaciones que inducen o inhiben la apoptosis, candidatas, validación con Gillespie y gráficos tornado. |
| `4-Conditional_Generative_Modeling_Stochastic_Apoptosis_Kinetics_NSF-20260721T145644Z-1-001/` | Cap. 3. Modelo generativo basado en flujos normalizantes | Notebook del CNSF (generación de datos, entrenamiento, evaluación), conjuntos de datos, modelos entrenados y gráficos de evaluación para η = 1, 100 y 300. |
---

## Flujo de trabajo

```mermaid
flowchart TD
    M["Modelo: K.txt, M.txt, X.txt<br/>(49 reacciones, 40 especies)"] --> S1["1.1.1 main.cpp<br/>conjunto de barrido"]
    M --> S2["2.1.1 simulacion_combinada.cpp<br/>conjunto de combinaciones"]
    M --> S3["conjunto aleatorio<br/>(Data_Set/X0-all.bin)"]
    S1 --> A1["1.2.1 notebook de sensibilidad<br/>→ 1.3-Graphics (Cap. 1)"]
    S2 --> E["2.1.2 agregar_concentraciones_etiquetas.cpp"]
    E --> SVM["2.2.1 notebook SVM<br/>→ 2.3 modelo .joblib, 2.4 figuras"]
    S3 --> SVM
    SVM --> B["3.1.1 / 3.1.2 búsqueda de combinaciones<br/>→ 3.2-Results"]
    B --> V["3.3 validación con Gillespie"]
    B --> T["3.4.1 gráficos tornado"]
    C["Red reducida de 6 especies<br/>(Gillespie en Numba)"] --> N["Carpeta 4: notebook CNSF<br/>→ Datasets, Models, ηPlots (Cap. 3)"]
```

---

## El modelo: archivos K, M y X

El modelo de la vía intrínseca tiene **40 especies y 49 reacciones** (las reversibles cuentan como dos). Se define con tres archivos de texto, y los simuladores en C++ leen su versión binaria:

| Archivo | Qué contiene | Versión binaria que lee el C++ |
|---|---|---|
| `K.txt` | Una constante por línea, en el orden de las reacciones (49 valores útiles, ya en molécula⁻¹ s⁻¹ o s⁻¹). | `K.bin`: 49 `float32` |
| `M.txt` | Una fila por reacción (49 filas + 1 fila de relleno). Las 40 primeras columnas son el cambio de cada especie; las 2 últimas, los índices (empezando en 1) de los reactivos que entran en la propensidad. El índice 41 es una especie ficticia que vale 1 (reacción de primer orden). | `M.bin`: 50 × 42 `int32` |
| `X.txt` | Concentraciones iniciales basales de las 40 especies, en número de moléculas, seguidas de un 1 (la especie ficticia). | `X.bin`: 41 `float32` |

Los mismos `K`, `M` y `X` (idénticos byte a byte) están copiados en las cuatro carpetas que simulan con el modelo completo:

- `1-Sensibility Results/1.1-Data Set/1.1.1-Via Intrinseca 3.0 general 10 sim de las 1000 sim de las 12 mol v3/`
- `2-SVM Results/2.1-Data Set/2.1.1-VI Datos/`
- `3-Combination for ind or inh of Apoptosis/3.3-Test/3.3.1-VI Gillespie_Prueba_SVM_induccion/`
- `3-Combination for ind or inh of Apoptosis/3.3-Test/3.3.2-VI Gillespie_Prueba_SVM_inhibicion/`

**Orden de las 40 especies** (índice de C++, empezando en 0):

```
 0 Disc        10 C8Pro3      20 Apaf         30 XIAP-ProC9
 1 ProC8       11 C3          21 Apoptosome   31 XIAP-C9
 2 DiscProC8   12 Bax         22 ProC9        32 XIAP-C3
 3 Disc2ProC8  13 tBidBax     23 Apop-ProC9   33 Apaf2
 4 P4341       14 tBid2Bax    24 C9           34 CytCm
 5 C8          15 Bax2        25 C9ProC3      35 Smacm
 6 Bid         16 Bcl2        26 Apop-2ProC9  36 ProC6
 7 C8Bid       17 Bcl2-tBid   27 XIAP         37 C6
 8 tBid        18 Bcl2-Bax    28 Smac         38 C3Pro6
 9 ProC3       19 CytC        29 XIAP-Smac    39 C6ProC8
```

Las **12 moléculas** con concentración inicial distinta de cero, que son las que se varían en toda la tesis, siempre en este orden: ProC8 (1), Bid (6), tBid (8), ProC3 (9), Bax (12), Bcl2 (16), Apaf (20), ProC9 (22), XIAP (27), CytCm (34), Smacm (35), ProC6 (36).

En todos los simuladores, las reacciones de índice 41 y 42 (CytCm → CytC y Smacm → Smac) solo están activas cuando Bax2 ≥ 12040, y la simulación termina cuando C3 llega a 12040 moléculas (10 nM) o se alcanza el tiempo máximo. La célula se etiqueta como muerta si C3 alcanza el umbral antes de T_max = 3500 s.

`REPRODUCIR.md` incluye un script que imprime las 49 reacciones de forma legible y otro que convierte los `.txt` en `.bin`.

---

## Carpeta 1: análisis de sensibilidad (capítulo 1)

```
1-Sensibility Results/
├── 1.1-Data Set/   ← en Google Drive (ver «Archivos en Google Drive»)
│   └── 1.1.1-Via Intrinseca 3.0 general 10 sim de las 1000 sim de las 12 mol v3/
│       ├── main.cpp                    Simulador de Gillespie del barrido
│       ├── ejecutar_simulaciones.sh    Lanza las 120000 simulaciones (4 en paralelo, se puede reanudar)
│       ├── K.txt  M.txt  X.txt         Modelo (y K.bin, M.bin, X.bin)
│       └── resultados_bin/
│           └── <Molécula>/             Una carpeta por cada una de las 12 moléculas
│               ├── 1-concentraciones/conc_RRR_FFFF.bin   10000 archivos (réplica RRR, valor de f FFFF)
│               ├── 2-tiempos/time_RRR_FFFF.bin           10000 archivos
│               ├── X0-<Molécula>.bin, etiquetas-<Molécula>.bin   (auxiliares, ver abajo)
│               └── Generar Etiquetas2.nb
├── 1.2-Code/
│   └── 1.2.1-Analisis_sensibilidad_C3.ipynb   Análisis completo del barrido
└── 1.3-Graphics/                              Salida del notebook
    ├── fig_*.png                              Figuras del capítulo 1
    ├── tabla_resumen_sensibilidad.csv         Fronteras f*, sensibilidades, tiempos por molécula
    ├── tabla_para_tesis.csv                   Versión resumida para la tabla de la tesis
    ├── datos_replicas_formato_largo.csv       Una fila por réplica (las 120000 simulaciones)
    └── apendice_por_molecula/
        ├── <Molécula>.png                     Figura de 4 paneles por molécula
        ├── <Molécula>_por_concentracion.csv   Estadísticas por valor de f
        └── figura_combinada.png
```

**Conjunto de barrido.** Para cada molécula, el multiplicador f = X/X₀ recorre 1000 valores equiespaciados entre 0 y 11 con 10 réplicas cada uno, manteniendo las otras 11 moléculas en su valor basal. Las simulaciones se prolongan hasta 4500 s. En el nombre `conc_RRR_FFFF.bin`, `RRR` es la réplica (1–10) y `FFFF` el índice del valor de f (1–1000), con f = 11·(FFFF − 1)/999.

**Notebook `1.2.1`.** Lee los `conc_*.bin` y `time_*.bin` de las 12 carpetas y calcula P(muerte), la frontera de supervivencia f*, los tiempos t_C3, t_muerte y la duración, la sensibilidad local y la variabilidad entre réplicas. Guarda en `1.3-Graphics/` todas las figuras y tablas del capítulo.

---

## Carpeta 2: SVM (capítulo 2)

```
2-SVM Results/
├── 2.1-Data Set/   ← en Google Drive (ver «Archivos en Google Drive»)
│   ├── 2.1.1-VI Datos/
│   │   ├── generar_diseno_combinado.py         Diseño LHS del conjunto de combinaciones
│   │   ├── simulacion_combinada.cpp            Simulador que lee una fila del diseño
│   │   ├── ejecutar_simulaciones_combinadas.sh Lanza las simulaciones de entrenamiento y prueba
│   │   ├── K.txt  M.txt  X.txt                 Modelo (idéntico al de la carpeta 1)
│   │   ├── diseno_simulaciones/
│   │   │   ├── design_entrenamiento_combinado.bin   198000 filas × 12 multiplicadores
│   │   │   ├── design_test_combinado.bin            39600 filas × 12 multiplicadores
│   │   │   └── combos_*.csv / combos_*.txt          Combinación, fila inicial y número de muestras
│   │   └── resultados_bin/
│   │       ├── entrenamiento_combinado/<Combinación>/   1980 carpetas (100 simulaciones cada una)
│   │       │   ├── 1-concentraciones/conc_NNN.bin
│   │       │   ├── 2-tiempos/time_NNN.bin
│   │       │   ├── concentraciones.bin   12 concentraciones iniciales por simulación
│   │       │   └── etiquetas.bin         destino celular (0 viva, 1 muerta)
│   │       ├── test_combinado/<Combinación>/            1980 carpetas (20 simulaciones cada una)
│   │       └── Data_Set/
│   │           ├── X0-all.bin            Conjunto aleatorio: 60102 × 12 concentraciones iniciales
│   │           └── etiquetas-all.bin     Conjunto aleatorio: 60102 etiquetas
│   └── 2.1.2-Code para generar etiquetas/
│       ├── agregar_concentraciones_etiquetas.cpp   Crea concentraciones.bin y etiquetas.bin en cada combinación
│       └── Ejecucion.txt                           Comandos para compilarlo y ejecutarlo
├── 2.2-Code/
│   ├── 2.2.1-svm_destino_celular_random.ipynb          Rejilla C × γ (25 puntos), validación cruzada, modelo final
│   └── 2.2.1-svm_destino_celular_random - zoom.ipynb   Ampliación de la rejilla: C = 20 y 50 con γ = 0.1
├── 2.3-Model SVM/
│   └── modelo_destino_celular_svm_random.joblib   Modelo final (C = 10, γ = 0.1)
└── 2.4-Graphics/
    ├── 1_rendimiento_gridsearch_random.png   F1-macro de la rejilla
    ├── 2_matriz_random.png                   Matriz de confusión en prueba
    ├── 3_curva_roc_random.png                Curva ROC
    ├── 4_sobreajuste_random.png              Entrenamiento frente a prueba
    ├── 5_precision_recall_viva.png           Curva precisión-recall de la clase viva
    └── C=50,20 gamma=0.1/                    Las mismas figuras y el modelo de la ampliación
```

**Conjunto de combinaciones.** Para cada una de las 1980 combinaciones de 1 a 8 moléculas (de las 11 distintas de tBid), siempre junto con tBid, se generan multiplicadores con hipercubo latino: las moléculas de la combinación en [0, 11]; tBid en [0, 0.40] en la mitad de las muestras y en [0.40, 11] en la otra mitad; el resto queda en 1. Son 100 simulaciones por combinación para entrenamiento (semilla 42) y 20 para prueba (semilla 2024), hasta 3500 s.

**Conjunto aleatorio.** 60102 simulaciones en las que las 12 moléculas toman a la vez multiplicadores uniformes en [0, 11]. Solo están los datos ya procesados (`Data_Set/`); ver [Lo que no está en el repositorio](#lo-que-no-está-en-el-repositorio).

**Modelo `.joblib`.** Es un diccionario con las claves `modelo`, `escalador`, `pipeline` (StandardScaler → RandomUnderSampler → SVC con núcleo RBF), `ratio` y `resumen`. Lo cargan los notebooks de la carpeta 3.

---

## Carpeta 3: búsqueda y validación de combinaciones (capítulo 2 y anexo A)

```
3-Combination for ind or inh of Apoptosis/
├── 3.1-Code/
│   ├── 3.1.1-Analisis de induccion de apoptosis.ipynb   tBid en su rango de supervivencia (0.05–0.40):
│   │                                                    combinaciones que provocan la muerte
│   └── 3.1.2-Analisis de inhibicion de apoptosis.ipynb  tBid en su rango de muerte (0.56–9.2):
│                                                        combinaciones que mantienen viva la célula
├── 3.2-Results/   ← en Google Drive (ver «Archivos en Google Drive»)
│   ├── 3.2.1-Combinaciones_que_inducen_apoptosis/
│   │   ├── resultados_NN_<Combinación>.csv          Una por cada una de las 2047 combinaciones
│   │   │                                             (1000 configuraciones evaluadas con la SVM)
│   │   ├── RESUMEN_GLOBAL_TODAS_LAS_COMBINACIONES.csv   Ranking de todas las combinaciones
│   │   ├── COMBINACIONES_CANDIDATAS_APOPTOSIS.csv       Configuraciones con P(apoptosis) ≥ 0.90
│   │   ├── mejor_combinacion_por_numero_variables.csv
│   │   ├── efecto_individual_11_moleculas.csv
│   │   ├── control_tBid.csv                             Control: solo se varía tBid
│   │   ├── CANDIDATOS_PARA_GILLESPIE.csv
│   │   ├── CANTIDADES_PARA_TEST_GILLESPIE_INDUCCION.csv  Las 25 candidatas (Anexo A), en número de moléculas
│   │   ├── 01_candidatos_vs_numero_variables.png, 02_efecto_individual.png
│   │   └── validacion_SVM/                               Validación de la SVM por número de moléculas
│   │       ├── validacion_por_numero_moleculas.csv
│   │       ├── test_predictions_completas.csv
│   │       ├── F1_vs_numero_moleculas.png, FalsePositiveRate_vs_numero_moleculas.png
│   │       └── tBid_rango_no_muerte.png
│   ├── 3.2.2-Combinaciones_que_inhiben_apoptosis/   Igual, para la inhibición
│   │                                                (COMBINACIONES_CANDIDATAS_RESCATE.csv,
│   │                                                 control_tBid_apoptosis.csv,
│   │                                                 CANTIDADES_PARA_TEST_GILLESPIE_INHIBICION.csv: 29 candidatas)
│   ├── Inducen la apoptosis.zip
│   └── Inhiben la apoptosis.zip
├── 3.3-Test/                                        Validación de las candidatas con Gillespie
│   ├── 3.3.1-VI Gillespie_Prueba_SVM_induccion/
│   │   ├── main.cpp                       Simulador: lee un vector de 12 concentraciones de Lista-Prueba-*.bin
│   │   ├── ejecutar_simulacionesV2.sh     10 réplicas por candidata y 10 del control con solo tBid
│   │   ├── K.txt  M.txt  X.txt
│   │   ├── Lista-Prueba-Ind.bin           25 vectores × 12 concentraciones
│   │   ├── Generar Lista de Prueba-Induccion/
│   │   │   ├── CANTIDADES_PARA_TEST_GILLESPIE_INDUCCION.csv
│   │   │   ├── Extraer Cantidades para probar- Ind.nb   CSV → Lista-Prueba-Ind.bin
│   │   │   └── Lista-Prueba-Ind.bin
│   │   └── resultados_bin/
│   │       ├── combinacion/   conc_CCC_RRR.bin, time_CCC_RRR.bin + Comprobar combinaciones-Ind.nb
│   │       └── prueba_tBid/   tBid_CCC_RRR.bin, time_CCC_RRR.bin + Comprobar tBid-Ind.nb
│   └── 3.3.2-VI Gillespie_Prueba_SVM_inhibicion/   Igual, con Lista-Prueba-Inh.bin (29 vectores)
└── 3.4-Graphics/
    ├── 3.4.1-Generar_graficos_tornado.py   Un gráfico tornado por candidata
    ├── 3.4.2-graficos_tornado/
    │   ├── apoptosis/   todas_las_combinaciones/, top3_mayor_probabilidad/, top3_menor_probabilidad/,
    │   │                top3_menor_perturbacion/, top3_menor_score_general/
    │   └── rescate/     las mismas subcarpetas
    └── 3.4.2-graficos_tornado.zip
```

**Búsqueda.** Para cada combinación de 1 a 11 moléculas (2047 en total) se generan 1000 configuraciones, la SVM estima P(apoptosis) en cada una y se calcula una puntuación que favorece una probabilidad alta con la menor perturbación posible. De ahí salen las candidatas que se validan con Gillespie.

**Validación.** Cada candidata se simula 10 veces con las 12 concentraciones del vector (`combinacion/`) y 10 veces cambiando solo tBid y dejando el resto en su valor basal (`prueba_tBid/`). En la inducción, el control debe sobrevivir y la combinación morir; en la inhibición, al revés. Las simulaciones llegan hasta 4500 s y se etiquetan con T_max = 3500 s.

---

## Carpeta 4: modelo generativo CNSF (capítulo 3)

```
4-Conditional_Generative_Modeling_Stochastic_Apoptosis_Kinetics_NSF-20260721T145644Z-1-001/
├── Results/
│   ├── Conditional_Generative_Modeling_Stochastic_Apoptosis_Kinetics_NSF.ipynb   Versión final del notebook
│   ├── Datasets/
│   │   ├── SIMS1000_noSubSample.npz            η = 1   (459.6 MB)  ← en Google Drive
│   │   ├── SIMS1000_SS_factor_100.npz          η = 100
│   │   ├── SIMS1000_SS_factor_300.npz          η = 300
│   │   └── *_scaler.joblib, *_species.joblib   Escalador y nombres de especies de cada conjunto
│   └── Models/
│       ├── nsf_sub1_enc3h128_fl6_b16.pth       Modelo η = 1
│       ├── nsf_sub100_enc3h128_fl6_b16.pth     Modelo η = 100
│       ├── nsf_sub300_enc3h128_fl6_b16.pth     Modelo η = 300
│       └── legacy_versions/                    Puntos de control intermedios (no usados en la tesis)
├── 1Plots/  100Plots/  300Plots/   Evaluación de cada modelo
│   ├── nll.txt                                 NLL en prueba
│   ├── wasserstein_all.csv, wasserstein_summary.csv
│   ├── hist_*.pdf, best_hist_*.pdf             Distribuciones de una transición
│   ├── traj_*.pdf, err_*.pdf                   Trayectorias autorregresivas y su error
│   └── wasserstein_species_boxplot.pdf, wasserstein_time_hist.pdf
├── Result plots/                               Copia de 1Plots, 100Plots y 300Plots
└── Conditional_Generative_Modeling_Stochastic_Apoptosis_Kinetics_NSF.ipynb   Versión anterior del notebook
```

El CNSF usa una **red reducida de 6 especies** (S, pC3, S·pC3, C3, I, C3·I) y 5 constantes, definidas dentro del notebook. El conjunto de datos son 1000 trayectorias de Gillespie con concentraciones iniciales aleatorias (S entre 10000 y 20000, pC3 entre 15000 y 20000, I entre 2500 y 7500), hasta 3600 s o hasta que C3 llega a 12040. η es el factor de submuestreo: se conserva 1 de cada η estados de cada trayectoria. Los nombres `SIMS1000_SS_factor_100` y `nsf_sub100` corresponden a η = 100.

El notebook está pensado para Google Colab: busca los datos en `MyDrive/AML/Datasets/` y los modelos en `MyDrive/AML/Models/`, y guarda la evaluación en `MyDrive/AML/<η>Plots/`.

---

## Formato de los archivos binarios

Todos los binarios son *little-endian*, sin cabecera.

| Archivo | Tipo | Contenido |
|---|---|---|
| `K.bin` | float32 × 49 | Constantes cinéticas |
| `M.bin` | int32 × 50 × 42 | Matriz estequiométrica + índices de reactivos |
| `X.bin` | float32 × 41 | Concentraciones basales + especie ficticia (=1) |
| `conc_*.bin`, `tBid_*.bin` | float32, bloques de 40 | Estado inicial; estado en el instante en que aparece la primera C3 (si aparece); estado final |
| `time_*.bin` | float32 | Los tiempos de esos mismos estados (2 o 3 valores). El último es t_final |
| `concentraciones.bin`, `X0-*.bin` | float32, bloques de 12 | Concentraciones iniciales de las 12 moléculas, una simulación por bloque |
| `etiquetas.bin`, `etiquetas-*.bin` | int32 | 1 si t_final menor que 3500 s (muerta), 0 si no (viva) |
| `design_*.bin` | float32, bloques de 12 | Multiplicadores f de las 12 moléculas, una fila por simulación |
| `Lista-Prueba-*.bin` | float32, bloques de 12 | Concentraciones (en número de moléculas) de las candidatas |

Para leer un archivo en Python:

```python
import numpy as np
estados = np.fromfile("conc_001_0001.bin", dtype=np.float32).reshape(-1, 40)
tiempos = np.fromfile("time_001_0001.bin", dtype=np.float32)
muerta  = tiempos[-1] < 3500
```

---

## De dónde sale cada figura de la tesis

| Figura de la tesis | Archivo de origen en el repositorio |
|---|---|
| `fig_heatmap_pmuerte`, `fig_pmuerte_todas_moleculas`, `fig_heatmap_tc3`, `fig_heatmap_duracion`, `fig_plano_latencia_duracion`, `fig_tornado_sensibilidad`, `fig_variabilidad_cv` | `1-Sensibility Results/1.3-Graphics/` (notebook 1.2.1) |
| `Bcl2`, `ProC8` (4 paneles) | `1-Sensibility Results/1.3-Graphics/apendice_por_molecula/` |
| `Bcl2_pmuerte`, `ProC8_pmuerte`, `tBid_pmuerte`, `*_tiempos` | Dibujadas a partir de `1.3-Graphics/datos_replicas_formato_largo.csv` (ver [Lo que no está](#lo-que-no-está-en-el-repositorio)) |
| `1_rendimiento_gridsearch_random`, `2_matriz_random`, `3_curva_roc_random`, `5_precision_recall_viva` | `2-SVM Results/2.4-Graphics/` (notebook 2.2.1) |
| Tornado de las candidatas (`1_ProC3_Bcl2_XIAP_Smacm`, `1_Bax`, …) | `3-Combination…/3.4-Graphics/3.4.2-graficos_tornado/{apoptosis,rescate}/top3_menor_score_general/` |
| Tablas de candidatas (Anexo A) | `3.2-Results/3.2.*/CANTIDADES_PARA_TEST_GILLESPIE_*.csv` |
| `cnsf_hist_*`, `cnsf_wass_*`, `cnsf_traj_*` | Datos de `4-…/1Plots`, `100Plots`, `300Plots` y del notebook CNSF |

Las versiones finales que aparecen en la tesis se redibujaron con un mismo estilo a partir de estos datos.

---

## Archivos auxiliares

No forman parte del flujo principal, pero se conservan:

- **Ejecutables y objetos compilados** (`simulacion`, `simulacion_combinada`, `main`, `main.o`, `gmain.exe`, `obj/`, `bin/`): se regeneran al compilar. Los proyectos de Code::Blocks (`*.cbp`, `*.layout`, `*.depend`) solo sirven para abrir el código en ese IDE.
- **Notebooks de Mathematica** (`*.nb`): exploración y comprobaciones.
  - `Wolfram/`, `leer datos en binario.nb`, `Procesar data.nb`: gráficos de trayectorias.
  - `Generar Etiquetas2.nb` (en cada carpeta de molécula del barrido) y `Comprobar si la X[C3] es la misma que entreno.nb`: crean `X0-<Molécula>.bin` y `etiquetas-<Molécula>.bin` en formato de la SVM. Ningún notebook de Python del flujo principal los usa.
  - `Generar Etiquetas1.nb`: lee los `concentraciones.bin` de las combinaciones para revisarlos.
  - `Extraer Cantidades para probar-*.nb`: convierten el CSV de candidatas en `Lista-Prueba-*.bin`.
  - `Comprobar *.nb`: cuentan cuántas réplicas murieron en la validación.
  
  `REPRODUCIR.md` da equivalentes en Python de los dos últimos.
- `salida.log`: registro de la última ejecución de los scripts de simulación.
- `concentraciones.bin`, `tiempos.bin`, `X (Copy).txt` en las carpetas de simuladores: restos de corridas de prueba.
- `Reacciones importantes.txt`: nota sobre la condición de Bax2 de las reacciones 41 y 42.
- `.ipynb_checkpoints/`: copias automáticas de Jupyter.

---

## Lo que no está en el repositorio

- **El código que generó el conjunto aleatorio.** Solo están los datos procesados (`2-SVM Results/2.1-Data Set/2.1.1-VI Datos/resultados_bin/Data_Set/`). `REPRODUCIR.md` explica cómo regenerar un conjunto equivalente con `simulacion_combinada.cpp`.
- **Un conversor de `K.txt`, `M.txt` y `X.txt` a `.bin`.** `REPRODUCIR.md` incluye uno en Python que reproduce byte a byte los `.bin` actuales.
- **El notebook que dibuja las versiones finales de las figuras de la tesis** (`graficos_tesis-v3.ipynb`) y los CSV intermedios que usa para las figuras del CNSF y de la rejilla de la SVM.

---

## Archivos grandes

| Ruta | Tamaño aproximado | Observación |
|---|---|---|
| `1-Sensibility Results/1.1-Data Set/.../resultados_bin/` | unos 240000 archivos pequeños | Simulaciones crudas del barrido |
| `2-SVM Results/2.1-Data Set/2.1.1-VI Datos/resultados_bin/` | unos 475000 archivos pequeños | Simulaciones crudas de las combinaciones |
| `3-Combination…/3.2-Results/3.2.*/resultados_*.csv` | unos 700 MB por carpeta | Evaluación de la SVM en todas las combinaciones |
| `4-…/Results/Datasets/SIMS1000_noSubSample.npz` | 459.6 MB | Conjunto de datos del CNSF con η = 1 |

Ninguno de estos está en GitHub: están comprimidos en [Google Drive](https://drive.google.com/drive/folders/19Bu9mkkjeIAye3_2FgUHlNkgV60AGEEk?usp=sharing) (ver [Archivos en Google Drive](#archivos-en-google-drive)). También se pueden regenerar siguiendo `REPRODUCIR.md`.

---

## Software necesario

- **Simulaciones (C++ y bash):** Linux o WSL en Windows, `g++` y `bash` 4.3 o superior. El código usa `mkdir(ruta, 0777)` y `getpid()`, que no compilan con MinGW en Windows.
- **Python 3.10 o superior:** `numpy`, `pandas`, `scipy`, `matplotlib`, `scikit-learn`, `imbalanced-learn`, `joblib`, `requests`, `tkinter` (diálogos para elegir carpetas).
- **CNSF:** `torch`, `nflows`, `numba`. Se ejecutó en Google Colab con GPU.
- **Mathematica:** opcional, solo para los notebooks auxiliares.
