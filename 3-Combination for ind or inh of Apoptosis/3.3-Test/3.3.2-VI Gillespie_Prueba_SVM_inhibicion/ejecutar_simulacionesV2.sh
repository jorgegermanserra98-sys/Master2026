#!/bin/bash

# --- CONFIGURACIÓN MANUAL ---
VECTORES_BIN="Lista-Prueba-Inh.bin"    # binario con N vectores de 12 floats (real32) cada uno
NUM_COMPONENTES=12             # ProC8,Bid,tBid,ProC3,Bax,Bcl2,Apaf,ProC9,XIAP,CytCm,Smacm,ProC6
REPS_PER_COMBO=10              # simulaciones por combinación (para estadística)
MAX_PROCESOS=4
# ----------------------------

BYTES_POR_VECTOR=$((NUM_COMPONENTES * 4))
TOTAL_BYTES=$(stat -c%s "$VECTORES_BIN")
N_VECTORES=$((TOTAL_BYTES / BYTES_POR_VECTOR))

if [ $((TOTAL_BYTES % BYTES_POR_VECTOR)) -ne 0 ]; then
    echo "ADVERTENCIA: el tamaño de $VECTORES_BIN ($TOTAL_BYTES bytes) no es múltiplo exacto de $BYTES_POR_VECTOR bytes."
fi

echo "Iniciando análisis (con reanudación)..."
echo "Vectores detectados en $VECTORES_BIN: $N_VECTORES | Repeticiones por combinación: $REPS_PER_COMBO"

for ((combo=1; combo<=N_VECTORES; combo++)); do

    echo "-------------------------------------------------------"
    echo "VECTOR $combo / $N_VECTORES"
    echo "-------------------------------------------------------"

    # --- 1) Prueba de control: solo tBid varía (no debería haber muerte celular) ---
    DIR_CONC_TBID="resultados_bin/prueba_tBid/1-concentraciones"
    DIR_TIME_TBID="resultados_bin/prueba_tBid/2-tiempos"
    mkdir -p "$DIR_CONC_TBID" "$DIR_TIME_TBID"

    lanzadas=0
    saltadas=0
    for rep in $(seq 1 $REPS_PER_COMBO); do
        FILE_CONC=$(printf "%s/tBid_%03d_%03d.bin" "$DIR_CONC_TBID" "$combo" "$rep")
        FILE_TIME=$(printf "%s/time_%03d_%03d.bin" "$DIR_TIME_TBID" "$combo" "$rep")

        if [ -s "$FILE_CONC" ] && [ -s "$FILE_TIME" ]; then
            saltadas=$((saltadas + 1))
            continue
        fi

        ./simulacion "$rep" "$combo" "tbid" "$VECTORES_BIN" &
        lanzadas=$((lanzadas + 1))

        if [ $(jobs -r | wc -l) -ge $MAX_PROCESOS ]; then
            wait -n
        fi
    done
    wait
    echo "  Prueba tBid vector $combo: $lanzadas lanzadas, $saltadas ya existían."

    # --- 2) Combinación completa: las 12 moléculas del vector (debería inducir muerte) ---
    DIR_CONC_COMBO="resultados_bin/combinacion/1-concentraciones"
    DIR_TIME_COMBO="resultados_bin/combinacion/2-tiempos"
    mkdir -p "$DIR_CONC_COMBO" "$DIR_TIME_COMBO"

    lanzadas=0
    saltadas=0
    for rep in $(seq 1 $REPS_PER_COMBO); do
        FILE_CONC=$(printf "%s/conc_%03d_%03d.bin" "$DIR_CONC_COMBO" "$combo" "$rep")
        FILE_TIME=$(printf "%s/time_%03d_%03d.bin" "$DIR_TIME_COMBO" "$combo" "$rep")

        if [ -s "$FILE_CONC" ] && [ -s "$FILE_TIME" ]; then
            saltadas=$((saltadas + 1))
            continue
        fi

        ./simulacion "$rep" "$combo" "combo" "$VECTORES_BIN" &
        lanzadas=$((lanzadas + 1))

        if [ $(jobs -r | wc -l) -ge $MAX_PROCESOS ]; then
            wait -n
        fi
    done
    wait
    echo "  Combinación vector $combo: $lanzadas lanzadas, $saltadas ya existían."

done

echo "-------------------------------------------------------"
echo "¡Análisis completo! Los $N_VECTORES vectores fueron procesados."
