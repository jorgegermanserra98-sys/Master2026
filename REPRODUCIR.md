# Cómo reproducir los resultados de la tesis

Esta guía explica, paso a paso, cómo volver a generar todos los resultados de la tesis, qué produce cada paso y qué hay que tocar si se cambian las constantes cinéticas, las concentraciones iniciales o las reacciones del modelo. Para saber dónde está cada archivo, ver [`README.md`](README.md).

---

## Contenido

0. [Preparación](#0-preparación)
1. [El modelo: ver, cambiar y convertir K, M y X](#1-el-modelo-ver-cambiar-y-convertir-k-m-y-x)
2. [Capítulo 1: conjunto de barrido y análisis de sensibilidad](#2-capítulo-1-conjunto-de-barrido-y-análisis-de-sensibilidad)
3. [Capítulo 2: conjuntos de datos de la SVM](#3-capítulo-2-conjuntos-de-datos-de-la-svm)
4. [Capítulo 2: entrenamiento de la SVM](#4-capítulo-2-entrenamiento-de-la-svm)
5. [Capítulo 2: búsqueda de combinaciones](#5-capítulo-2-búsqueda-de-combinaciones)
6. [Capítulo 2 y anexo A: validación con Gillespie](#6-capítulo-2-y-anexo-a-validación-con-gillespie)
7. [Gráficos tornado](#7-gráficos-tornado)
8. [Capítulo 3: modelo generativo CNSF](#8-capítulo-3-modelo-generativo-cnsf)
9. [Qué hay que repetir según lo que se cambie](#9-qué-hay-que-repetir-según-lo-que-se-cambie)
10. [Problemas frecuentes](#10-problemas-frecuentes)

---

## 0. Preparación

> **Primero, descarga las carpetas que están en Google Drive.** Las carpetas `1-Sensibility Results/1.1-Data Set/`, `2-SVM Results/2.1-Data Set/`, `3-Combination for ind or inh of Apoptosis/3.2-Results/` y el archivo `4-…/Results/Datasets/SIMS1000_noSubSample.npz` no están en GitHub, sino comprimidos en:
> **https://drive.google.com/drive/folders/19Bu9mkkjeIAye3_2FgUHlNkgV60AGEEk?usp=sharing**
>
> Descomprime cada una **en la misma ruta** dentro del repositorio. Los simuladores en C++ y los scripts de los pasos 2, 3 y 6 están dentro de `1.1-Data Set` y `2.1-Data Set`, y las candidatas de los pasos 6 y 7 están en `3.2-Results`, así que sin ellas esos pasos no funcionan. La lista completa está en la sección «Archivos en Google Drive» de [`README.md`](README.md).

### 0.1 Dónde se ejecuta cada cosa

| Parte | Dónde | Por qué |
|---|---|---|
| Simuladores en C++ y scripts `.sh` | Linux o **WSL** (Ubuntu dentro de Windows) | Usan `bash`, `wait -n`, `stat -c` y `mkdir(ruta, 0777)`, que no existen en Windows nativo. |
| Notebooks de las carpetas 1, 2 y 3 | Python en Windows (Anaconda) o en Linux con pantalla | Abren diálogos de `tkinter` para elegir carpetas. |
| Notebook del CNSF (carpeta 4) | Google Colab con GPU | Entrena redes neuronales con PyTorch. |

### 0.2 Instalar lo necesario

En WSL o Linux:

```bash
sudo apt update
sudo apt install -y build-essential python3 python3-numpy python3-pandas
```

En el Python donde se ejecutarán los notebooks:

```bash
pip install numpy pandas scipy matplotlib scikit-learn imbalanced-learn joblib requests jupyterlab
```

`tkinter` viene con Python en Windows y con Anaconda. En Ubuntu: `sudo apt install python3-tk`.

### 0.3 Variables con las rutas

Las carpetas tienen espacios en el nombre, así que **las rutas siempre van entre comillas**. Desde WSL, el disco `D:` está en `/mnt/d`. Al abrir cada terminal, pega este bloque (cambia la primera línea si el repositorio está en otro sitio):

```bash
REPO="/mnt/d/GitHub/Master Tesis Repository/Simulaci-n-computacional-del-proceso-de-apoptosis"
SENS="$REPO/1-Sensibility Results/1.1-Data Set/1.1.1-Via Intrinseca 3.0 general 10 sim de las 1000 sim de las 12 mol v3"
COMB="$REPO/2-SVM Results/2.1-Data Set/2.1.1-VI Datos"
ETIQ="$REPO/2-SVM Results/2.1-Data Set/2.1.2-Code para generar etiquetas"
BUSQ="$REPO/3-Combination for ind or inh of Apoptosis"
IND="$BUSQ/3.3-Test/3.3.1-VI Gillespie_Prueba_SVM_induccion"
INH="$BUSQ/3.3-Test/3.3.2-VI Gillespie_Prueba_SVM_inhibicion"
```

### 0.4 Antes de repetir simulaciones: guardar las anteriores

**Todos los scripts de simulación se saltan las simulaciones cuyos archivos ya existen** (para poder reanudar si se cortan). Si cambias el modelo y vuelves a lanzarlos sin mover los resultados viejos, no simulan nada. Antes de cada paso de simulación, renombra la carpeta de resultados:

```bash
cd "$SENS" && mv resultados_bin resultados_bin_original
```

Es mejor renombrar que borrar, para poder comparar.

### 0.5 Cuánto tarda

En el clúster usado en la tesis, con 4 procesos en paralelo, el ritmo fue de unas **22700 simulaciones por día** (unos 3.8 s por simulación). Si tu máquina tiene más núcleos, sube `MAX_PROCESOS` en los scripts `.sh` y el tiempo baja casi en proporción.

| Paso | Simulaciones | Tiempo con 4 procesos |
|---|---|---|
| Barrido (capítulo 1) | 120000 | unos 5.3 días |
| Combinaciones, entrenamiento y prueba | 237600 | unos 10.5 días |
| Aleatorio | 60102 | unos 2.6 días |
| Validación de candidatas | 540 | menos de 1 hora |

Para dejar algo corriendo aunque cierres la terminal, lánzalo con `nohup … > salida.log 2>&1 &` y sigue el progreso con `tail -f salida.log`.

---

## 1. El modelo: ver, cambiar y convertir K, M y X

Los simuladores en C++ leen `K.bin`, `M.bin` y `X.bin`, que son la versión binaria de `K.txt`, `M.txt` y `X.txt`. **Siempre se editan los `.txt` y después se regeneran los `.bin`.** Los cuatro simuladores usan copias idénticas de estos archivos, así que después de cualquier cambio hay que copiarlos a las cuatro carpetas (paso 1.5).

### 1.1 Formato de los archivos

**`K.txt`**: una constante por línea. Las 49 primeras son las de las reacciones, en el mismo orden que las filas de `M.txt`; la línea 50 (un 0) no se usa. Las de segundo orden ya están en molécula⁻¹ s⁻¹ (constante en nM⁻¹ s⁻¹ dividida por N_A·Ω = 1204) y las de primer orden en s⁻¹.

**`M.txt`**: 50 filas de 42 enteros. Cada una de las 49 primeras es una reacción:

- Columnas 1 a 40: cuánto cambia cada especie al ocurrir la reacción (−1 se consume una, +1 se produce una, 0 no cambia; puede ser −7, +2, etc.).
- Columnas 41 y 42: los dos reactivos que entran en la propensidad, con índices que **empiezan en 1** (la especie 1 es Disc, la 2 es ProC8…). El índice **41** es una especie ficticia que vale siempre 1: se usa en la segunda columna de las reacciones de primer orden.

La propensidad que calcula el C++ es `a = k · X[r1] · X[r2]`. La fila 50 (`0 … 0 42 42`) es de relleno y no se usa.

**`X.txt`**: las 40 concentraciones iniciales basales en número de moléculas, en el orden de las especies, seguidas de un **1** (la especie ficticia). Lo que venga después no se usa.

> **Ojo con la numeración.** Las filas de `K.txt` y `M.txt` no siguen la numeración de la tabla de reacciones de la tesis: en la tabla, una reacción reversible ocupa una fila, y aquí ocupa dos (ida y vuelta). Por ejemplo, las reacciones 25 y 26 de la tabla, que dependen de Bax2, son aquí las filas 42 y 43 (índices 41 y 42 en C++). Usa el script del paso 1.2 para ver qué es cada fila.

### 1.2 Ver las reacciones de forma legible

Guarda esto como `ver_reacciones.py` en una carpeta con `K.txt`, `M.txt` y `X.txt`, y ejecútalo con `python3 ver_reacciones.py`:

```python
import numpy as np

ESPECIES = ["Disc","ProC8","DiscProC8","Disc2ProC8","P4341","C8","Bid","C8Bid",
            "tBid","ProC3","C8Pro3","C3","Bax","tBidBax","tBid2Bax","Bax2","Bcl2",
            "Bcl2-tBid","Bcl2-Bax","CytC","Apaf","Apoptosome","ProC9","Apop-ProC9",
            "C9","C9ProC3","Apop-2ProC9","XIAP","Smac","XIAP-Smac","XIAP-ProC9",
            "XIAP-C9","XIAP-C3","Apaf2","CytCm","Smacm","ProC6","C6","C3Pro6","C6ProC8"]

K = np.loadtxt("K.txt")[:49]
M = np.loadtxt("M.txt", dtype=int).reshape(50, 42)
X = np.loadtxt("X.txt")[:40]

def lado(coefs):
    return " + ".join((f"{-c if c < 0 else c} " if abs(c) != 1 else "") + ESPECIES[j]
                      for j, c in coefs) or "∅"

for i in range(49):
    fila = M[i]
    reac = [(j, c) for j, c in enumerate(fila[:40]) if c < 0]
    prod = [(j, c) for j, c in enumerate(fila[:40]) if c > 0]
    propens = " · ".join(ESPECIES[r - 1] if r <= 40 else "1" for r in fila[40:42])
    nota = "  [solo si Bax2 >= 12040]" if i in (41, 42) else ""
    print(f"fila {i+1:2d} (i={i:2d})  k={K[i]:.4g}   {lado(reac)} -> {lado(prod)}"
          f"   | a = k·{propens}{nota}")

print("\nConcentraciones iniciales distintas de cero:")
for j, v in enumerate(X):
    if v:
        print(f"  X[{j:2d}] {ESPECIES[j]:12s} = {v:.0f}")
```

Sale una línea por reacción, por ejemplo:

```
fila 13 (i=12)  k=1.7e-07   tBid + Bax -> tBidBax   | a = k·tBid · Bax
fila 42 (i=41)  k=0.01   CytCm -> CytC   | a = k·CytCm · Bax2  [solo si Bax2 >= 12040]
```

`fila` es la línea de `K.txt` y `M.txt` que hay que editar; `i` es el índice que usa el C++.

### 1.3 Qué editar según el cambio

**Cambiar una constante cinética.** Cambia el número en la línea correspondiente de `K.txt` (la `fila` del paso 1.2). No hay que recompilar nada: los simuladores leen `K.bin` al arrancar. Sigue con 1.4 y 1.5.

**Cambiar concentraciones iniciales basales.** Cambia el valor en `X.txt` (línea = índice de la especie + 1). Además, actualiza los valores basales que están escritos a mano en:

- `3-Combination…/3.1-Code/3.1.1-…ipynb` y `3.1.2-…ipynb`: `valores_base = np.array([39732, 30100, 151000, …])`
- `3-Combination…/3.4-Graphics/3.4.1-Generar_graficos_tornado.py`: diccionario `valores_base`

Sigue con 1.4 y 1.5.

**Cambiar una reacción existente** (reactivos, productos o estequiometría). Edita su fila en `M.txt`: las 40 primeras columnas y los dos índices de la propensidad. Sigue con 1.4 y 1.5.

**Añadir reacciones.** Añádelas **al final** de las 49 actuales, para no mover los índices 41 y 42 de las reacciones de Bax2:

1. En `M.txt`, inserta la fila nueva justo antes de la fila de relleno `0 … 0 42 42`, que tiene que seguir siendo la última.
2. En `K.txt`, añade su constante después de la línea 49.
3. Cambia `K_SIZE = 49` por el nuevo número de reacciones en los tres simuladores: `main.cpp` (carpeta 1.1.1), `simulacion_combinada.cpp` (2.1.1) y `main.cpp` (3.3.1 y 3.3.2).
4. Cambia `N_REAC` en el conversor del paso 1.4.
5. Recompila los simuladores (lo hace cada paso de simulación).

**Añadir especies.** Añádelas **al final** de las 40 actuales (índices 40, 41… en C++) para no mover ninguna de las que se usan por índice. Luego:

1. En `M.txt` añade una columna por especie nueva antes de las dos columnas de reactivos, y cambia el índice de la especie ficticia en esas dos columnas de 41 a N + 1 (N = nuevo número de especies) y el de la fila de relleno de 42 a N + 2.
2. En `X.txt` pon las N concentraciones y después el 1 de la especie ficticia.
3. Cambia `X_SIZE = 40` en los tres simuladores y en `agregar_concentraciones_etiquetas.cpp`, y `N_COMPONENTES = 40` en el notebook 1.2.1.
4. Añade el nombre de la especie al final de `MOLECULA_NAMES` en `ejecutar_simulaciones.sh` y de `ESPECIES` en `ver_reacciones.py`.
5. Cambia `N_ESP` en el conversor del paso 1.4.

**Otros valores escritos en el código** que habría que revisar según el cambio:

| Qué | Dónde | Valor actual |
|---|---|---|
| Reacciones que dependen de Bax2 | `if ((i == 41 \|\| i == 42) && X[15] < BAX2_THRESHOLD)` en los tres simuladores | índices 41 y 42; Bax2 es `X[15]` |
| Umbral de Bax2 **y** umbral de C3 (se usa la misma constante para los dos) | `BAX2_THRESHOLD` en los tres simuladores | 12040 |
| Índice de C3 | `C3_INDEX` (en el `main.cpp` de 1.1.1 la condición de parada usa `X[11]` directamente) | 11 |
| Tiempo máximo de simulación | condición `while` al final del bucle: `t < 4500.0f` (1.1.1, 3.3.x) y `t < 3500.0f` (2.1.1) | 4500 s y 3500 s |
| T_max para decidir si la célula muere | `TIEMPO_LIMITE` en `agregar_concentraciones_etiquetas.cpp`; `T_MAX` en el notebook 1.2.1; `T_MAX` en los scripts de comprobación del paso 6 | 3500 s |
| Índices de las 12 moléculas que se varían | `INDICES_A_PROCESAR` (`ejecutar_simulaciones.sh`), `PERTURB_INDICES` (`simulacion_combinada.cpp`, `agregar_concentraciones_etiquetas.cpp`), `MOL_INDICES` (`main.cpp` de 3.3) | 1, 6, 8, 9, 12, 16, 20, 22, 27, 34, 35, 36 |
| Rangos de tBid | `generar_diseno_combinado.py` (0.40), `TBID_SAFE_*` en 3.1.1 (0.05–0.40), `TBID_APOPTOSIS_*` en 3.1.2 (0.56–9.2) | ver capítulo 1 |

Si cambias el modelo, los rangos de tBid probablemente cambien. Sácalos de la tabla de regiones de tBid que da el análisis de sensibilidad (paso 2) y actualízalos en esos tres archivos antes del paso 3.

### 1.4 Convertir los `.txt` en `.bin`

Guarda esto como `txt_a_bin.py` y ejecútalo en la carpeta donde estén los `.txt` (`python3 txt_a_bin.py`):

```python
import numpy as np

N_REAC, N_ESP = 49, 40          # si cambias el modelo, cambia estos dos números

K = np.loadtxt("K.txt")[:N_REAC].astype(np.float32)
M = np.loadtxt("M.txt", dtype=np.int32).reshape(N_REAC + 1, N_ESP + 2)
X = np.loadtxt("X.txt")[:N_ESP + 1].astype(np.float32)

assert X[N_ESP] == 1, "el último valor de X debe ser 1 (especie ficticia)"
K.tofile("K.bin"); M.tofile("M.bin"); X.tofile("X.bin")
print("K.bin:", K.size, "valores | M.bin:", M.shape, "| X.bin:", X.size, "valores")
```

Con los `.txt` actuales produce exactamente los mismos `.bin` que hay en el repositorio (comprobado byte a byte). Si `np.loadtxt` da error con `M.txt`, revisa que todas las filas tengan el mismo número de columnas.

### 1.5 Copiar el modelo a las cuatro carpetas

Edita los `.txt` en una sola carpeta (por ejemplo `$SENS`), convierte y copia:

```bash
cd "$SENS"
python3 txt_a_bin.py
for D in "$COMB" "$IND" "$INH"; do cp K.txt M.txt X.txt K.bin M.bin X.bin "$D/"; done
md5sum "$SENS"/K.bin "$COMB"/K.bin "$IND"/K.bin "$INH"/K.bin   # los cuatro deben coincidir
```

---

## 2. Capítulo 1: conjunto de barrido y análisis de sensibilidad

### 2.1 Simular el barrido

```bash
cd "$SENS"
mv resultados_bin resultados_bin_original          # solo si vas a repetirlo (ver 0.4)
g++ -O2 -o simulacion main.cpp
chmod +x ejecutar_simulaciones.sh
nohup ./ejecutar_simulaciones.sh > salida.log 2>&1 &
tail -f salida.log
```

**Qué hace.** Para cada una de las 12 moléculas de `INDICES_A_PROCESAR`, recorre 1000 valores del multiplicador f entre 0 y 11 (`R_VALUES`) con 10 réplicas cada uno (`REPS_PER_R`), 4 simulaciones a la vez (`MAX_PROCESOS`). Cada simulación es `./simulacion <réplica> <índice_f> <molécula> <índice_especie>`: multiplica la concentración basal de esa especie por f = 11·(índice_f − 1)/999 y simula hasta que C3 llega a 12040 o t = 4500 s.

**Qué produce.** En `resultados_bin/<Molécula>/`:

- `1-concentraciones/conc_RRR_FFFF.bin`: estado inicial, estado al aparecer la primera C3 y estado final (40 valores cada uno).
- `2-tiempos/time_RRR_FFFF.bin`: los tiempos de esos estados.

Son 10000 de cada por molécula, 240000 archivos en total. El log muestra la molécula en curso y cuántas simulaciones se lanzaron o se saltaron.

Para probar que todo funciona antes de lanzar las 120000, ejecuta una sola simulación y mírala:

```bash
./simulacion 1 92 tBid 8
python3 -c "import numpy as np; print(np.fromfile('resultados_bin/tBid/2-tiempos/time_001_0092.bin', np.float32))"
```

(f = 1 corresponde al índice 91.82, así que el 92 es casi el estado basal: la célula debe morir en unos 3270 s).

### 2.2 Analizar el barrido

Abre `1-Sensibility Results/1.2-Code/1.2.1-Analisis_sensibilidad_C3.ipynb` en Jupyter. En la celda de configuración:

```python
CARPETA_RAIZ   = r"D:\GitHub\Master Tesis Repository\Simulaci-n-computacional-del-proceso-de-apoptosis\1-Sensibility Results\1.1-Data Set\1.1.1-Via Intrinseca 3.0 general 10 sim de las 1000 sim de las 12 mol v3\resultados_bin"
CARPETA_SALIDA = r"D:\GitHub\Master Tesis Repository\Simulaci-n-computacional-del-proceso-de-apoptosis\1-Sensibility Results\1.3-Graphics"
```

(si `CARPETA_RAIZ` no existe, el notebook abre dos diálogos para elegir la carpeta de datos y la de salida; `CARPETA_SALIDA` se crea si no existe). Los demás parámetros de esa celda:

| Parámetro | Valor | Qué es |
|---|---|---|
| `T_MAX` | 3500 | Si t_final ≥ T_MAX, la réplica se cuenta como viva. Puede subirse hasta 4500, que es hasta donde llegan las simulaciones (así se hizo el análisis de dependencia con T_max de la tesis). |
| `MIN_MUERTAS` | 5 | Mínimo de réplicas muertas (de 10) para calcular estadísticas de tiempos. |
| `MULT_MAX` | 11 | Máximo del multiplicador. |
| `X0_MANUAL` | `{}` | Valor basal de cada molécula; si está vacío se calcula como el máximo del barrido / 11. |
| `VENTANA_SENS` | (0.8, 1.2) | Rango de f para la sensibilidad local. |
| `N_BOOT`, `SEED` | 200, 0 | Remuestreos bootstrap para el intervalo de confianza de f*. |
| `MOSTRAR_FIGURAS` | `True` | `False` para solo guardar (más rápido). |

Ejecuta todas las celdas (Run All). Tarda unos minutos, sobre todo en leer los 240000 archivos.

**Qué produce en `1.3-Graphics/`:**

| Archivo | Contenido |
|---|---|
| `tabla_resumen_sensibilidad.csv` | Por molécula: frontera de supervivencia f* (con intervalo bootstrap), sensibilidad local, tiempos y variabilidad |
| `tabla_para_tesis.csv` | Las columnas de la tabla resumen del capítulo 1 |
| `datos_replicas_formato_largo.csv` | Una fila por simulación: molécula, f, réplica, destino, t_C3, t_muerte |
| `fig_heatmap_pmuerte.png`, `fig_heatmap_tc3.png`, `fig_heatmap_duracion.png` | Mapas de calor de P(muerte), t_C3 y duración frente a f |
| `fig_pmuerte_todas_moleculas.png` | P(muerte) frente a f para las 12 moléculas |
| `fig_plano_latencia_duracion.png` | Latencia frente a duración |
| `fig_tornado_sensibilidad.png` | Sensibilidad local de cada molécula |
| `fig_variabilidad_cv.png` | Coeficiente de variación entre réplicas |
| `fig_resumen_ventanas_supervivencia.png` | Rangos de f en los que la célula sobrevive |
| `fig_ejemplo_Bcl2.png` | Figura de 4 paneles de la molécula de ejemplo (`MOLECULA_EJEMPLO`) |
| `apendice_por_molecula/<Molécula>.png` y `_por_concentracion.csv` | Figura y tabla de cada molécula |

Las regiones de tBid (siempre vive, transición, siempre muere) que salen de este análisis son las que definen los rangos de tBid de los pasos 3 y 5.

---

## 3. Capítulo 2: conjuntos de datos de la SVM

La SVM se entrena con dos conjuntos: el **de combinaciones** (pasos 3.1 a 3.3) y el **aleatorio** (paso 3.4). Los dos usan el modelo de la carpeta `2.1.1-VI Datos`.

### 3.1 Generar el diseño del conjunto de combinaciones

```bash
cd "$COMB"
python3 generar_diseno_combinado.py
```

**Qué hace.** Para cada combinación de 1 a 8 moléculas (`K_MIN`, `K_MAX`) de las 11 distintas de tBid (1980 combinaciones), genera multiplicadores por hipercubo latino: las moléculas de la combinación en [0, 11]; tBid en [0, 0.40] en la mitad de las muestras y en [0.40, 11] en la otra; el resto en 1. 100 muestras por combinación para entrenamiento (semilla 42) y 20 para prueba (semilla 2024).

**Qué produce** en `diseno_simulaciones/`:

- `design_entrenamiento_combinado.bin` (198000 × 12) y `design_test_combinado.bin` (39600 × 12): multiplicadores, una fila por simulación.
- `combos_*.csv`: combinación, nombre de carpeta, k, fila inicial y número de muestras.
- `combos_*.txt`: lo mismo en formato `carpeta|fila_inicial|n`, que lee el script de simulación.

Con las mismas semillas, el diseño sale idéntico al de la tesis.

### 3.2 Simular las combinaciones

```bash
cd "$COMB"
mv resultados_bin resultados_bin_original     # solo si vas a repetirlo (ver 0.4)
g++ -O2 -o simulacion_combinada simulacion_combinada.cpp
chmod +x ejecutar_simulaciones_combinadas.sh
nohup ./ejecutar_simulaciones_combinadas.sh > salida.log 2>&1 &
tail -f salida.log
```

**Qué hace.** Para cada línea de `combos_*.txt` y cada muestra, ejecuta `./simulacion_combinada <fila> <conjunto> <diseño.bin> <carpeta> <n>`, que lee la fila del diseño, multiplica las concentraciones basales de las 12 moléculas y simula hasta que C3 llega a 12040 o t = 3500 s. El log muestra el progreso cada 2000 simulaciones.

**Qué produce.** `resultados_bin/entrenamiento_combinado/<Combinación>/` y `resultados_bin/test_combinado/<Combinación>/`, cada una con `1-concentraciones/conc_NNN.bin` y `2-tiempos/time_NNN.bin`.

> Si moviste `resultados_bin`, copia de vuelta la carpeta `Data_Set` del conjunto aleatorio (`cp -r resultados_bin_original/Data_Set resultados_bin/`), salvo que vayas a regenerarla en el paso 3.4.

### 3.3 Etiquetar las combinaciones

```bash
cd "$ETIQ"
g++ -O2 -o agregar_concentraciones_etiquetas agregar_concentraciones_etiquetas.cpp
cd "$COMB"
"$ETIQ/agregar_concentraciones_etiquetas" resultados_bin/entrenamiento_combinado resultados_bin/test_combinado
```

**Qué hace.** En cada carpeta de combinación lee el estado inicial de cada simulación (las 12 moléculas) y su tiempo final, y etiqueta como muerta (1) si t_final es menor que 3500 s (`TIEMPO_LIMITE`) y como viva (0) si no.

**Qué produce.** En cada carpeta de combinación, `concentraciones.bin` (n × 12 float32) y `etiquetas.bin` (n int32). En pantalla, una línea por combinación con el número de muertas y vivas.

### 3.4 Conjunto aleatorio

El código original del conjunto aleatorio **no está en el repositorio**; solo están sus datos procesados en `resultados_bin/Data_Set/` (`X0-all.bin`, 60102 × 12 concentraciones, y `etiquetas-all.bin`). Si no cambias el modelo, usa esos archivos y salta al paso 4.

Si cambias el modelo, puedes generar un conjunto equivalente con `simulacion_combinada`, porque basta con un diseño en el que las 12 moléculas tengan multiplicadores uniformes en [0, 11]:

**a) Diseño.** Guarda como `disenar_random.py` en `$COMB` y ejecútalo (`python3 disenar_random.py`):

```python
import os
import numpy as np

N_SIM = 60102        # simulaciones del conjunto aleatorio de la tesis
BLOQUE = 1000        # simulaciones por carpeta
SEMILLA = 7

rng = np.random.default_rng(SEMILLA)
F = rng.uniform(0.0, 11.0, size=(N_SIM, 12)).astype(np.float32)

os.makedirs("diseno_simulaciones", exist_ok=True)
F.tofile("diseno_simulaciones/design_random.bin")
with open("diseno_simulaciones/combos_random.txt", "w") as f:
    for b, inicio in enumerate(range(0, N_SIM, BLOQUE), start=1):
        f.write(f"bloque_{b:03d}|{inicio + 1}|{min(BLOQUE, N_SIM - inicio)}\n")
print("filas:", F.shape[0], "| bloques:", b)
```

**b) Simulación.** En `ejecutar_simulaciones_combinadas.sh`, añade debajo de las otras dos líneas `DATASETS[...]`:

```bash
DATASETS["random"]="diseno_simulaciones/design_random.bin"
```

(comenta con `#` las de entrenamiento y prueba si ya terminaron) y lánzalo como en 3.2. Las simulaciones originales llegaban a 5000 s, y estas paran en 3500 s, pero la etiqueta es la misma, porque solo depende de si C3 llega al umbral antes de 3500 s.

**c) Etiquetas y unión.**

```bash
cd "$COMB"
"$ETIQ/agregar_concentraciones_etiquetas" resultados_bin/random
```

y después, en `$COMB`, guarda y ejecuta `unir_random.py`:

```python
import glob
import os
import numpy as np

carpetas = sorted(glob.glob("resultados_bin/random/bloque_*"))
X = np.concatenate([np.fromfile(os.path.join(c, "concentraciones.bin"), dtype=np.float32) for c in carpetas])
y = np.concatenate([np.fromfile(os.path.join(c, "etiquetas.bin"), dtype=np.int32) for c in carpetas])

os.makedirs("resultados_bin/Data_Set_nuevo", exist_ok=True)
X.tofile("resultados_bin/Data_Set_nuevo/X0-all.bin")
y.tofile("resultados_bin/Data_Set_nuevo/etiquetas-all.bin")
print(f"{y.size} simulaciones | muertas: {y.sum()} | vivas: {y.size - y.sum()}")
```

**Qué produce.** `resultados_bin/Data_Set_nuevo/` con los dos archivos en el mismo formato que `Data_Set/`. En la tesis, el 15.1 % de las células de este conjunto quedaron vivas. Con un modelo distinto la proporción cambiará.

---

## 4. Capítulo 2: entrenamiento de la SVM

Abre `2-SVM Results/2.2-Code/2.2.1-svm_destino_celular_random.ipynb` y ejecuta todas las celdas. Se abren cinco diálogos, en este orden:

| Diálogo | Qué elegir |
|---|---|
| "Carpeta de simulaciones random" | `2-SVM Results/2.1-Data Set/2.1.1-VI Datos/resultados_bin/Data_Set` (o `Data_Set_nuevo`). La carpeta debe tener solo los dos `.bin`: el notebook toma el más grande como concentraciones y el más pequeño como etiquetas. |
| "Carpeta entrenamiento_combinado" | `…/resultados_bin/entrenamiento_combinado` |
| "Carpeta test_combinado" | `…/resultados_bin/test_combinado` |
| "Seleccionar carpeta de guardado" | `2-SVM Results/2.4-Graphics` |
| "Guardar modelo de destino celular" | `2-SVM Results/2.3-Model SVM/modelo_destino_celular_svm_random.joblib` |

Si los diálogos no se abren (por ejemplo, en un servidor sin pantalla), cada celda tiene una línea comentada para escribir la ruta a mano.

**Qué hace.**

1. Divide el conjunto aleatorio en 80 % de entrenamiento y 20 % de prueba, de forma estratificada (`random_state=42`), y les suma las combinaciones de entrenamiento y de prueba.
2. Para cada uno de los 25 pares C ∈ {0.5, 1, 2, 5, 10} × γ ∈ {0.2, 0.1, 0.05, 0.025, 0.01}, hace validación cruzada de 5 pliegues con F1-macro. El *pipeline* es StandardScaler → RandomUnderSampler (iguala vivas y muertas solo en los pliegues de entrenamiento) → SVC con núcleo RBF.
3. Elige automáticamente el mejor par y entrena el modelo final con `probability=True`.
4. Lo evalúa en el conjunto de prueba.

Es el paso más lento de Python: unas 7 horas la búsqueda en rejilla (incluida la ampliación) y unos 20 minutos el modelo final.

**Qué produce.**

- En `2.4-Graphics/`: `1_rendimiento_gridsearch_random.png` (F1-macro de la rejilla), `2_matriz_random.png`, `3_curva_roc_random.png`, `4_sobreajuste_random.png`, `5_precision_recall_viva.png`.
- El modelo `.joblib`: un diccionario con `modelo`, `escalador`, `pipeline`, `ratio` y `resumen`.
- En pantalla: la tabla de la rejilla, los mejores parámetros (en la tesis, C = 10 y γ = 0.1), el informe de clasificación y el AUC.

**Ampliación de la rejilla.** Si el mejor valor queda en un borde de la rejilla, se amplía en esa dirección. Para eso está `2.2.1-svm_destino_celular_random - zoom.ipynb`, igual al anterior pero con C ∈ {20, 50} y γ = 0.1. Sus salidas se guardaron en `2.4-Graphics/C=50,20 gamma=0.1/`. Si cambia el modelo, cambia los valores de `param_grid` según dónde quede el mejor.

---

## 5. Capítulo 2: búsqueda de combinaciones

Hay dos notebooks en `3-Combination for ind or inh of Apoptosis/3.1-Code/`, uno para cada sentido:

| Notebook | tBid fijo en | Busca combinaciones que | Carpeta de salida |
|---|---|---|---|
| `3.1.1-Analisis de induccion de apoptosis.ipynb` | su rango de supervivencia, f entre 0.05 y 0.40 (`TBID_SAFE_MIN_MULT`, `TBID_SAFE_MAX_MULT`) | hagan morir a la célula | `3.2.1-Combinaciones_que_inducen_apoptosis` |
| `3.1.2-Analisis de inhibicion de apoptosis.ipynb` | su rango de muerte, f entre 0.56 y 9.2 (`TBID_APOPTOSIS_MIN_MULT`, `TBID_APOPTOSIS_MAX_MULT`) | mantengan viva a la célula | `3.2.2-Combinaciones_que_inhiben_apoptosis` |

Antes de ejecutarlos:

- Si cambiaste las concentraciones basales, actualiza `valores_base` (paso 1.3).
- Si cambió el modelo, actualiza los rangos de tBid con los del paso 2.
- La última celda envía una notificación al móvil por `ntfy.sh`. Si no tienes internet o no la quieres, borra o comenta el bloque `requests.post(…)` del final. Si falla, todo lo anterior ya quedó guardado.

Ejecuta todas las celdas. Se abren cuatro diálogos: el modelo `.joblib` (paso 4), la carpeta del conjunto aleatorio, `entrenamiento_combinado` y `test_combinado` (los mismos que en el paso 4).

**Qué hace.**

1. Reconstruye el conjunto de prueba de la SVM y la valida según el número de moléculas modificadas.
2. Calcula el control con solo tBid variando.
3. Para cada combinación de 1 a 11 moléculas (2047), genera 1000 configuraciones (`N_SAMPLES_PER_COMBINATION`) y la SVM estima P(apoptosis) en cada una.
4. Se quedan las configuraciones con P(apoptosis) ≥ 0.90 en la inducción (`MIN_PROB_APOPTOSIS`) o ≤ 0.10 en la inhibición, y se ordenan con una puntuación que premia la probabilidad y penaliza la perturbación.
5. Para cada número de moléculas se toman las mejores (`CANDIDATOS_TOP_N`) y de ahí salen las candidatas para Gillespie.

Cada notebook tarda unas 3 horas.

**Qué produce.** La carpeta de salida se crea **junto al notebook** (`os.getcwd()`), en `3.1-Code/`. Muévela después a `3.2-Results/`. Contiene:

| Archivo | Contenido |
|---|---|
| `resultados_NN_<Combinación>.csv` | Las 1000 configuraciones de cada combinación con su probabilidad |
| `RESUMEN_GLOBAL_TODAS_LAS_COMBINACIONES.csv` | Una fila por combinación, ordenadas por puntuación |
| `COMBINACIONES_CANDIDATAS_APOPTOSIS.csv` / `…_RESCATE.csv` | Todas las configuraciones que cumplen el criterio de probabilidad |
| `TOP_combinaciones_*.csv`, `mejor_combinacion_por_numero_variables.csv`, `resumen_por_numero_variables.csv` | Rankings |
| `efecto_individual_11_moleculas.csv`, `control_tBid*.csv` | Efecto de cada molécula sola y control |
| `CANDIDATOS_PARA_GILLESPIE.csv` | Candidatas con sus multiplicadores |
| **`CANTIDADES_PARA_TEST_GILLESPIE_INDUCCION.csv` / `…_INHIBICION.csv`** | **Las candidatas que se validan (25 y 29 en la tesis), en número de moléculas. Son las tablas del anexo A.** |
| `01_candidatos_vs_numero_variables.png`, `02_efecto_individual.png` | Figuras de resumen |
| `validacion_SVM/` | Exactitud, F1, FPR y FNR por número de moléculas, predicciones del conjunto de prueba y figura del rango de tBid |

---

## 6. Capítulo 2 y anexo A: validación con Gillespie

Se hace igual en `$IND` (inducción) y en `$INH` (inhibición). Aquí se muestra la inducción; para la inhibición cambia `IND` por `INH`, `Induccion` por `Inhibicion`, `INDUCCION` por `INHIBICION` e `Ind` por `Inh`.

### 6.1 Pasar las candidatas a binario

Copia el CSV de candidatas del paso 5 a la carpeta de la prueba:

```bash
cp "$BUSQ/3.2-Results/3.2.1-Combinaciones_que_inducen_apoptosis/CANTIDADES_PARA_TEST_GILLESPIE_INDUCCION.csv" \
   "$IND/Generar Lista de Prueba-Induccion/"
```

En el repositorio esto se hacía con `Extraer Cantidades para probar- Ind.nb` (Mathematica). En Python, guarda como `csv_a_lista.py` en `$IND` y ejecútalo:

```python
import numpy as np
import pandas as pd

CSV = "Generar Lista de Prueba-Induccion/CANTIDADES_PARA_TEST_GILLESPIE_INDUCCION.csv"
SALIDA = "Lista-Prueba-Ind.bin"
MOLECULAS = ["ProC8", "Bid", "tBid", "ProC3", "Bax", "Bcl2",
             "Apaf", "ProC9", "XIAP", "CytCm", "Smacm", "ProC6"]

df = pd.read_csv(CSV)
df[MOLECULAS].to_numpy(dtype=np.float32).tofile(SALIDA)
print(f"{len(df)} vectores escritos en {SALIDA}")
```

**Qué produce.** `Lista-Prueba-Ind.bin`: un vector de 12 concentraciones por candidata, en el orden del CSV. Con el CSV actual sale idéntico al del repositorio (25 vectores, 1200 bytes; 29 vectores y 1392 bytes en la inhibición).

### 6.2 Simular

```bash
cd "$IND"
mv resultados_bin resultados_bin_original     # solo si vas a repetirlo (ver 0.4)
g++ -O2 -o simulacion main.cpp
chmod +x ejecutar_simulacionesV2.sh
nohup ./ejecutar_simulacionesV2.sh > salida.log 2>&1 &
```

**Qué hace.** Para cada vector de `Lista-Prueba-Ind.bin` (`VECTORES_BIN` en el script):

- 10 simulaciones de **control** (`./simulacion <réplica> <vector> tbid <lista>`): solo cambia tBid al valor del vector y el resto queda en su valor basal.
- 10 simulaciones de la **combinación** (`… combo …`): cambian las 12 moléculas.

Todas llegan hasta 4500 s o hasta que C3 alcanza 12040. Tarda menos de una hora.

**Qué produce.**

- `resultados_bin/prueba_tBid/1-concentraciones/tBid_CCC_RRR.bin` y `2-tiempos/time_CCC_RRR.bin`
- `resultados_bin/combinacion/1-concentraciones/conc_CCC_RRR.bin` y `2-tiempos/time_CCC_RRR.bin`

`CCC` es el número de candidata (en el orden del CSV) y `RRR`, la réplica.

### 6.3 Contar cuántas réplicas murieron

En el repositorio esto se hacía con `Comprobar combinaciones-Ind.nb` y `Comprobar tBid-Ind.nb`. En Python, guarda como `contar_muertes.py` en `$IND` y ejecútalo:

```python
import glob
import re
import numpy as np
import pandas as pd

T_MAX = 3500.0
CSV = "Generar Lista de Prueba-Induccion/CANTIDADES_PARA_TEST_GILLESPIE_INDUCCION.csv"

def contar(subcarpeta):
    muertes = {}
    for ruta in glob.glob(f"resultados_bin/{subcarpeta}/2-tiempos/time_*.bin"):
        combo = int(re.search(r"time_(\d+)_\d+\.bin", ruta).group(1))
        t_final = np.fromfile(ruta, dtype=np.float32)[-1]
        muertes.setdefault(combo, []).append(t_final < T_MAX)
    return pd.Series({c: f"{sum(v)}/{len(v)}" for c, v in sorted(muertes.items())})

tabla = pd.DataFrame({"muertas_combinacion": contar("combinacion"),
                      "muertas_solo_tBid": contar("prueba_tBid")})
try:
    tabla.insert(0, "Combinacion", pd.read_csv(CSV)["Combinacion"].values[tabla.index - 1])
except FileNotFoundError:
    pass
print(tabla.to_string())
tabla.to_csv("resultado_validacion.csv")
```

**Qué produce.** Una tabla con una fila por candidata: el nombre de la combinación y cuántas de las 10 réplicas murieron con la combinación (`muertas_combinacion`) y con solo tBid (`muertas_solo_tBid`), en la forma `10/10`, `0/10`, etc. La muestra en pantalla y la guarda en `resultado_validacion.csv`. En la inducción, una candidata se confirma si la combinación muere y el control con solo tBid sobrevive; en la inhibición, al revés.

---

## 7. Gráficos tornado

```bash
cd "$BUSQ/3.2-Results"
python3 "../3.4-Graphics/3.4.1-Generar_graficos_tornado.py"
```

Hay que ejecutarlo **desde `3.2-Results`**, porque busca los CSV con rutas relativas (`3.2.1-Combinaciones_que_inducen_apoptosis/CANTIDADES_PARA_TEST_GILLESPIE_INDUCCION.csv` y el de la inhibición). Si cambiaste las concentraciones basales, actualiza antes el diccionario `valores_base` del script.

**Qué produce.** Una carpeta `graficos_tornado/` dentro de `3.2-Results`, con `apoptosis/` (rojo) y `rescate/` (verde). Cada una tiene `todas_las_combinaciones/` (un gráfico por candidata) y las tres mejores según cuatro criterios: `top3_mayor_probabilidad/`, `top3_menor_probabilidad/`, `top3_menor_perturbacion/` y `top3_menor_score_general/` (las que aparecen en la tesis). Muévela a `3.4-Graphics/3.4.2-graficos_tornado/`.

---

## 8. Capítulo 3: modelo generativo CNSF

El CNSF usa su propia red reducida de 6 especies, definida dentro del notebook. **No depende de `K`, `M` ni `X`**: cambiar el modelo completo no afecta a este capítulo, y viceversa.

### 8.1 Preparar Google Drive

El notebook es `4-…/Results/Conditional_Generative_Modeling_Stochastic_Apoptosis_Kinetics_NSF.ipynb` (la versión de la raíz de la carpeta 4 es anterior). Busca los datos en `MyDrive/AML/`. Crea en tu Google Drive:

```
MyDrive/AML/
├── Datasets/   ← copia aquí el contenido de 4-…/Results/Datasets/ (si quieres reutilizar los datos)
└── Models/     ← copia aquí el contenido de 4-…/Results/Models/   (si quieres reutilizar los modelos)
```

El archivo `SIMS1000_noSubSample.npz` (η = 1) no está en GitHub: descárgalo de [Google Drive](https://drive.google.com/drive/folders/19Bu9mkkjeIAye3_2FgUHlNkgV60AGEEk?usp=sharing) si quieres reutilizarlo. Si las carpetas están vacías, el notebook genera los datos y entrena desde cero. Abre el notebook en Colab y elige un entorno con GPU (Entorno de ejecución → Cambiar tipo de entorno).

### 8.2 Cambiar el sistema simulado

En la celda "System Parameters" (sección *Generacion de simulaciones Gillespie*) están:

| Parámetro | Valor | Qué es |
|---|---|---|
| `k_f1`, `k_r1`, `k_cat`, `k_f2`, `k_r2` | 2e-5, 2e-4, 0.002, 1e-4, 1e-4 | Constantes de la red reducida |
| `Tmax` | 3600 | Tiempo máximo (s) |
| `C3_thr` | 12040 | Umbral de C3 |
| `N_trayectorias` | 1000 | Trayectorias del conjunto de datos |

Los rangos de las concentraciones iniciales (S entre 10000 y 20000, pC3 entre 15000 y 20000, I entre 2500 y 7500) están en la función `generar_ensamble_variable`. Las reacciones están en `gillespie_first_reaction_numba` y `gillespie_one_trajectory`.

Si cambias constantes, cambia también las de la celda de evaluación (la última con código), que tiene su propia copia. Además, mueve o borra los `.npz` y `.pth` de Drive: si existen, el notebook los carga en lugar de generar datos y modelos nuevos.

### 8.3 Generar los datos, entrenar y evaluar (para cada η)

La variable `SUBSAMPLE` (celda *Dataset Pathing*) es η. Para cada η ∈ {1, 100, 300}:

1. Ejecuta las celdas de importación y configuración, y las de la sección *Generacion de simulaciones Gillespie* (funciones y parámetros). La celda siguiente, `todas_las_trayectorias = generar_ensamble_variable(...)`, está marcada *Optional, do not run* porque genera las 1000 trayectorias y usa mucha RAM: sáltala si el `.npz` de ese η ya está en `Datasets/`, y ejecútala si quieres datos nuevos. Las celdas de gráficos marcadas como opcionales se pueden saltar.
2. **Submuestreo.** En la celda del conjunto de datos, cambia la línea

   ```python
   X_raw, Y_raw, indices = generar_pares_e_indices(todas_las_trayectorias)
   ```

   por

   ```python
   trayectorias = subsamplear_ensamble(todas_las_trayectorias, SUBSAMPLE) if SUBSAMPLE > 1 else todas_las_trayectorias
   X_raw, Y_raw, indices = generar_pares_e_indices(trayectorias)
   ```

   El notebook guardado no hace este paso automáticamente; los conjuntos de la tesis con η = 100 y 300 se generaron aplicando `subsamplear_ensamble` antes.
3. Ejecuta las celdas de la sección *Neural Network implementation* (persistencia, arquitectura, entrenamiento, métricas, inferencia) y la de creación del modelo. Hiperparámetros: encoder de 3 capas y 128 neuronas, 6 capas de flujo, 16 *bins*, cola 5.
4. Ejecuta la celda de entrenamiento: Adam con tasa 1e-3, lotes de 16384, como máximo 500 épocas, parada temprana tras 50 sin mejora y reducción de la tasa a la mitad tras 20.
5. Ejecuta las dos celdas de la sección *Model Evaluation*.

**Qué produce.**

- `MyDrive/AML/Datasets/SIMS1000_SS_factor_<η>.npz` (o `SIMS1000_noSubSample.npz` si η = 1), con su `_scaler.joblib` y `_species.joblib`.
- `MyDrive/AML/Models/nsf_sub<η>_enc3h128_fl6_b16.pth`: pesos, optimizador e historial de pérdidas. Si el archivo existe, el entrenamiento continúa desde él.
- `MyDrive/AML/<η>Plots/`: `nll.txt`, `wasserstein_all.csv`, `wasserstein_summary.csv` (distancias de Wasserstein entre CNSF y Gillespie en 100 estados iniciales con 10000 muestras cada uno), histogramas `hist_*.pdf` y `best_hist_*.pdf`, trayectorias `traj_*.pdf` y errores `err_*.pdf`.

Copia esas carpetas a `4-…/Results/` y `4-…/` para actualizar el repositorio.

> La generación de trayectorias usa `np.random` sin semilla, así que un conjunto nuevo no será idéntico al de la tesis, aunque sí estadísticamente equivalente. Para reproducir exactamente los modelos de la tesis, usa los `.npz` del repositorio. La división entrenamiento/prueba sí es reproducible (`RANDOM_STATE_DS = 42`).

---

## 9. Qué hay que repetir según lo que se cambie

| Cambio | Pasos que hay que repetir |
|---|---|
| Una constante `k`, una concentración basal o una reacción del modelo completo | 1.4 y 1.5 → 2 → 3 (incluido 3.4) → 4 → 5 → 6 → 7. El capítulo 3 no cambia. |
| Solo T_max del análisis de sensibilidad (hasta 4500 s) | Solo 2.2, con otro `T_MAX`. |
| T_max de las etiquetas de la SVM | `TIEMPO_LIMITE` → 3.3 y 3.4 (el conjunto aleatorio del repositorio trae las etiquetas ya calculadas con 3500 s, así que hay que regenerarlo) → 4 → 5 → 6.3 (con el mismo `T_MAX`). Las simulaciones de combinaciones paran en 3500 s: para un T_max mayor hay que subir antes el límite de `simulacion_combinada.cpp` y repetir 3.2. |
| Rangos de tBid | 3.1 a 3.3 (si cambias el diseño) → 4 → 5 → 6 → 7. |
| Hiperparámetros de la SVM | 4 → 5 → 6 → 7. |
| Criterio o puntuación de la búsqueda | 5 → 6 → 7. |
| Constantes o concentraciones del sistema reducido | Solo 8. |

Al terminar, las figuras y tablas nuevas están en las carpetas `1.3-Graphics`, `2.4-Graphics`, `3.2-Results`, `3.4-Graphics` y `<η>Plots`.

---

## 10. Problemas frecuentes

**El script termina enseguida y dice "ya existían" o "MOLÉCULA YA COMPLETA".** Los resultados de una corrida anterior siguen ahí. Ver 0.4.

**`No such file or directory` o rutas cortadas en bash.** Falta poner la ruta entre comillas. Todas las carpetas del repositorio tienen espacios.

**`Error: falta K.bin o M.bin` o `No se pudo abrir X.bin`.** Los simuladores buscan los `.bin` en la carpeta desde la que se ejecutan. Haz `cd` a la carpeta del simulador antes de lanzarlo.

**`./simulacion: Permission denied` o `bad interpreter`.** Ejecuta `chmod +x` sobre el script y, si se editó en Windows, conviértelo a finales de línea de Linux: `sed -i 's/\r$//' ejecutar_simulaciones.sh`.

**Errores de `mkdir` al compilar en Windows.** El C++ usa funciones de Linux. Compila y ejecuta en WSL.

**Los diálogos de `tkinter` no aparecen.** Pueden quedar detrás de la ventana del navegador. Si se usa un servidor sin pantalla, escribe las rutas a mano en las líneas comentadas de cada celda.

**El notebook de la SVM carga mal el conjunto aleatorio.** La carpeta elegida debe tener solo `X0-all.bin` y `etiquetas-all.bin`, porque el notebook distingue los dos archivos por su tamaño.

**El CNSF se queda sin memoria en Colab.** Con η = 1 el conjunto de datos es muy grande (el `.npz` pesa 460 MB). Salta las celdas de gráficos opcionales, reinicia el entorno entre un η y otro, o usa un entorno con más memoria.
