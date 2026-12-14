# ============================================================
# GENERADOR DE GRÁFICOS TORNADO (uno por combinación)
#
# Para cada modelo (apoptosis-inducing / rescate) genera:
#
#   todas_las_combinaciones/         -> un gráfico por CADA
#                                        candidata a probar en
#                                        Gillespie
#   top3_mayor_probabilidad/         -> las 3 con mayor
#                                        P(apoptosis)
#   top3_menor_probabilidad/         -> las 3 con menor
#                                        P(apoptosis)
#   top3_menor_perturbacion/         -> las 3 que menos se
#                                        mueven del basal
#   top3_menor_score_general/        -> las 3 con mejor
#                                        (menor) Score_General
#
# Cada gráfico es de UNA sola combinación, en un solo color
# (rojo = induce apoptosis, verde = rescate/evita apoptosis).
# ============================================================

import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# 1. Moléculas y valores basales (mismos que en los notebooks)
# ------------------------------------------------------------

proteinas = [
    'ProC8', 'Bid', 'tBid', 'ProC3', 'Bax', 'Bcl2',
    'Apaf', 'ProC9', 'XIAP', 'CytCm', 'Smacm', 'ProC6'
]

valores_base = {
    'ProC8': 39732, 'Bid': 30100, 'tBid': 151000, 'ProC3': 120400,
    'Bax': 99932, 'Bcl2': 60200, 'Apaf': 96320, 'ProC9': 24080,
    'XIAP': 36120, 'CytCm': 60200, 'Smacm': 60200, 'ProC6': 24080
}

# ------------------------------------------------------------
# 2. Configuración de cada modelo
#
#    Ajustar rutas si los CSV están en otro lugar.
# ------------------------------------------------------------

MODELOS = [
    {
        'nombre': 'Induce apoptosis',
        'ruta_csv': os.path.join(
            '3.2.1-Combinaciones_que_inducen_apoptosis',
            'CANTIDADES_PARA_TEST_GILLESPIE_INDUCCION.csv'
        ),
        'carpeta_salida': 'graficos_tornado/apoptosis',
        'color': '#e34948',
        'columna_perturbacion': 'Min_Perturbacion_Apoptosis'
    },
    {
        'nombre': 'Evita apoptosis (rescate)',
        'ruta_csv': os.path.join(
            '3.2.2-Combinaciones_que_inhiben_apoptosis',
            'CANTIDADES_PARA_TEST_GILLESPIE_INHIBICION.csv'
        ),
        'carpeta_salida': 'graficos_tornado/rescate',
        'color': '#008300',
        'columna_perturbacion': 'Min_Perturbacion_Viva'
    }
]


def sanitizar_nombre_archivo(texto):
    """Convierte 'Bax + Bcl2 + XIAP' en 'Bax_Bcl2_XIAP', seguro
    para usar como nombre de archivo."""

    texto = texto.replace(' + ', '_')
    texto = re.sub(r'[^A-Za-z0-9_.-]', '', texto)

    return texto


def graficar_una_combinacion(
    fila,
    columna_perturbacion,
    color,
    nombre_modelo,
    ruta_salida
):
    """Genera y guarda un gráfico tornado para UNA sola
    combinación (fila del CSV de candidatas)."""

    multiplicadores = np.array([
        fila[p] / valores_base[p]
        for p in proteinas
    ])

    y_pos = np.arange(len(proteinas))

    fig, ax = plt.subplots(figsize=(9, 6.5))

    for i, v in enumerate(multiplicadores):

        izq, der = min(1.0, v), max(1.0, v)

        ax.barh(
            y_pos[i],
            der - izq,
            left=izq,
            height=0.6,
            color=color
        )

    ax.axvline(1.0, color='#666666', linestyle='--', linewidth=1)

    ax.set_xscale('log')
    ax.set_xlim(0.04, 12)
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 5, 11])
    ax.set_xticklabels(
        ['0.05x', '0.1x', '0.25x', '0.5x', '1x', '2x', '5x', '11x']
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(proteinas)
    ax.invert_yaxis()

    ax.set_xlabel('Multiplicador respecto al valor basal (escala logarítmica)')

    prob = fila.get('Prob_en_Min_Perturbacion', np.nan)
    score = fila.get('Score_General', np.nan)
    perturbacion = fila.get(columna_perturbacion, np.nan)

    ax.set_title(
        f"{nombre_modelo}: {fila['Combinacion']}\n"
        f"P(apoptosis)={prob*100:.1f}%  |  "
        f"Score={score:.3f}  |  "
        f"Perturbación={perturbacion:.3f}",
        fontsize=11
    )

    ax.grid(axis='x', which='both', alpha=0.3)

    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=200)
    plt.close(fig)


def generar_set_de_graficos(
    ruta_csv,
    carpeta_salida,
    color,
    columna_perturbacion,
    nombre_modelo
):

    df = pd.read_csv(ruta_csv)

    df = (
        df.sort_values('Score_General', ascending=True)
        .reset_index(drop=True)
    )

    subcarpetas = {
        'todas': os.path.join(
            carpeta_salida, 'todas_las_combinaciones'
        ),
        'top3_mayor_prob': os.path.join(
            carpeta_salida, 'top3_mayor_probabilidad'
        ),
        'top3_menor_prob': os.path.join(
            carpeta_salida, 'top3_menor_probabilidad'
        ),
        'top3_menor_pert': os.path.join(
            carpeta_salida, 'top3_menor_perturbacion'
        ),
        'top3_menor_score': os.path.join(
            carpeta_salida, 'top3_menor_score_general'
        )
    }

    for carpeta in subcarpetas.values():
        os.makedirs(carpeta, exist_ok=True)

    # --------------------------------------------------------
    # Todas las combinaciones candidatas para Gillespie
    # --------------------------------------------------------

    for i, fila in df.iterrows():

        nombre_archivo = (
            f"{i + 1:02d}_"
            f"{sanitizar_nombre_archivo(fila['Combinacion'])}.png"
        )

        graficar_una_combinacion(
            fila,
            columna_perturbacion,
            color,
            nombre_modelo,
            os.path.join(subcarpetas['todas'], nombre_archivo)
        )

    print(
        f"[{nombre_modelo}] {len(df)} gráficos guardados en "
        f"{subcarpetas['todas']}"
    )

    # --------------------------------------------------------
    # Top 3 mayor probabilidad de apoptosis
    # --------------------------------------------------------

    top_mayor = (
        df.dropna(subset=['Prob_en_Min_Perturbacion'])
        .sort_values('Prob_en_Min_Perturbacion', ascending=False)
        .head(3)
    )

    for rank, (_, fila) in enumerate(top_mayor.iterrows(), start=1):

        nombre_archivo = (
            f"{rank}_"
            f"{sanitizar_nombre_archivo(fila['Combinacion'])}.png"
        )

        graficar_una_combinacion(
            fila,
            columna_perturbacion,
            color,
            nombre_modelo,
            os.path.join(
                subcarpetas['top3_mayor_prob'], nombre_archivo
            )
        )

    # --------------------------------------------------------
    # Top 3 menor probabilidad de apoptosis
    # --------------------------------------------------------

    top_menor = (
        df.dropna(subset=['Prob_en_Min_Perturbacion'])
        .sort_values('Prob_en_Min_Perturbacion', ascending=True)
        .head(3)
    )

    for rank, (_, fila) in enumerate(top_menor.iterrows(), start=1):

        nombre_archivo = (
            f"{rank}_"
            f"{sanitizar_nombre_archivo(fila['Combinacion'])}.png"
        )

        graficar_una_combinacion(
            fila,
            columna_perturbacion,
            color,
            nombre_modelo,
            os.path.join(
                subcarpetas['top3_menor_prob'], nombre_archivo
            )
        )

    # --------------------------------------------------------
    # Top 3 menor perturbación (menos movimiento del basal)
    # --------------------------------------------------------

    top_pert = (
        df.dropna(subset=[columna_perturbacion])
        .sort_values(columna_perturbacion, ascending=True)
        .head(3)
    )

    for rank, (_, fila) in enumerate(top_pert.iterrows(), start=1):

        nombre_archivo = (
            f"{rank}_"
            f"{sanitizar_nombre_archivo(fila['Combinacion'])}.png"
        )

        graficar_una_combinacion(
            fila,
            columna_perturbacion,
            color,
            nombre_modelo,
            os.path.join(
                subcarpetas['top3_menor_pert'], nombre_archivo
            )
        )

    # --------------------------------------------------------
    # Top 3 menor Score general (las "mejores" combinadas)
    # --------------------------------------------------------

    top_score = (
        df.dropna(subset=['Score_General'])
        .sort_values('Score_General', ascending=True)
        .head(3)
    )

    for rank, (_, fila) in enumerate(top_score.iterrows(), start=1):

        nombre_archivo = (
            f"{rank}_"
            f"{sanitizar_nombre_archivo(fila['Combinacion'])}.png"
        )

        graficar_una_combinacion(
            fila,
            columna_perturbacion,
            color,
            nombre_modelo,
            os.path.join(
                subcarpetas['top3_menor_score'], nombre_archivo
            )
        )

    print(
        f"[{nombre_modelo}] Top 3 (probabilidad, perturbación, "
        f"score) guardados en subcarpetas de {carpeta_salida}"
    )


# ------------------------------------------------------------
# 3. Ejecutar para ambos modelos
# ------------------------------------------------------------

for modelo in MODELOS:

    generar_set_de_graficos(
        ruta_csv=modelo['ruta_csv'],
        carpeta_salida=modelo['carpeta_salida'],
        color=modelo['color'],
        columna_perturbacion=modelo['columna_perturbacion'],
        nombre_modelo=modelo['nombre']
    )

print("\nListo. Revisa la carpeta 'graficos_tornado/'.")
