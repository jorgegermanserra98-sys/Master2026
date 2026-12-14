#include <iostream>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <cstdio>
#include <algorithm>
#include <climits>
#include <vector>
#include <sstream>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

using namespace std;

const int K_SIZE = 49;
const int X_SIZE = 40;
const long int BAX2_THRESHOLD = 12040L;
const int C3_INDEX = 11;

// Cantidad de componentes en cada vector de concentraciones iniciales
const int NUM_MOL_VECTOR = 12;

// Orden FIJO de las 12 moleculas del vector de concentraciones iniciales:
// {ProC8, Bid, tBid, ProC3, Bax, Bcl2, Apaf, ProC9, XIAP, CytCm, Smacm, ProC6}
// mapeadas a su indice dentro del arreglo X (0-based), segun el orden original
// de MOLECULA_NAMES en el script bash.
const int MOL_INDICES[NUM_MOL_VECTOR] = {
    1,   // ProC8
    6,   // Bid
    8,   // tBid
    9,   // ProC3
    12,  // Bax
    16,  // Bcl2
    20,  // Apaf
    22,  // ProC9
    27,  // XIAP
    34,  // CytCm
    35,  // Smacm
    36   // ProC6
};
const int TBID_POS_IN_VECTOR = 2; // tBid es el 3er componente (indice 2) del vector

typedef long int Concentration_t;

inline float randomreal(float &r, float min_val, float max_val) {
    r = (max_val - min_val) * (float)rand() / RAND_MAX + min_val;
    return r;
}

static float X_base_float[X_SIZE + 1] = {0.0f};
static Concentration_t X_base_int[X_SIZE + 1] = {0L};
static bool X_base_loaded = false;

void load_X_base() {
    if (X_base_loaded) return;
    FILE *X_bin = fopen("X.bin", "rb");
    if (!X_bin) { fprintf(stderr, "No se pudo abrir X.bin\n"); exit(1); }
    fread(X_base_float, sizeof(float), X_SIZE + 1, X_bin);
    fclose(X_bin);
    for (int i = 0; i < X_SIZE + 1; ++i) X_base_int[i] = (Concentration_t)round(X_base_float[i]);
    X_base_loaded = true;
}

// Lee el vector "combo_idx" (1-based) desde el binario de vectores.
// El binario contiene N vectores de NUM_MOL_VECTOR floats (real32) cada uno,
// concatenados uno tras otro.
bool load_vector(const char *path, int combo_idx, float out[NUM_MOL_VECTOR]) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "No se pudo abrir %s\n", path); return false; }
    long offset = (long)(combo_idx - 1) * NUM_MOL_VECTOR * sizeof(float);
    if (fseek(f, offset, SEEK_SET) != 0) { fclose(f); return false; }
    size_t leidos = fread(out, sizeof(float), NUM_MOL_VECTOR, f);
    fclose(f);
    return leidos == (size_t)NUM_MOL_VECTOR;
}

int main(int argc, char *argv[]) {
    if (argc < 4) {
        fprintf(stderr, "Uso: %s <rep_idx> <combo_idx> <modo:combo|tbid> [ruta_vectores.bin]\n", argv[0]);
        return 1;
    }

    int rep_idx   = atoi(argv[1]);   // 1..REPS_PER_COMBO (repeticion dentro de la combinacion)
    int combo_idx = atoi(argv[2]);   // 1..N (indice del vector de concentraciones, 1-based)
    string modo   = argv[3];         // "combo" (12 moleculas) o "tbid" (solo control con tBid)
    string vec_path = (argc >= 5) ? argv[4] : "vectores.bin";

    if (modo != "combo" && modo != "tbid") {
        fprintf(stderr, "Modo invalido: %s (usar 'combo' o 'tbid')\n", modo.c_str());
        return 1;
    }

    load_X_base();

    float vec[NUM_MOL_VECTOR];
    if (!load_vector(vec_path.c_str(), combo_idx, vec)) {
        fprintf(stderr, "No se pudo leer el vector %d de %s\n", combo_idx, vec_path.c_str());
        return 1;
    }

    // Preparar rutas de carpetas segun el modo
    char path_conc[512], path_time[512];
    if (modo == "combo") {
        sprintf(path_conc, "resultados_bin/combinacion/1-concentraciones");
        sprintf(path_time, "resultados_bin/combinacion/2-tiempos");
    } else {
        sprintf(path_conc, "resultados_bin/prueba_tBid/1-concentraciones");
        sprintf(path_time, "resultados_bin/prueba_tBid/2-tiempos");
    }

    mkdir("resultados_bin", 0777);
    if (modo == "combo") mkdir("resultados_bin/combinacion", 0777);
    else mkdir("resultados_bin/prueba_tBid", 0777);
    mkdir(path_conc, 0777);
    mkdir(path_time, 0777);

    // Formato: COMBO (3 digitos) _ REP (3 digitos)
    char file_conc[512], file_time[512];
    if (modo == "combo") {
        sprintf(file_conc, "%s/conc_%03d_%03d.bin", path_conc, combo_idx, rep_idx);
        sprintf(file_time, "%s/time_%03d_%03d.bin", path_time, combo_idx, rep_idx);
    } else {
        sprintf(file_conc, "%s/tBid_%03d_%03d.bin", path_conc, combo_idx, rep_idx);
        sprintf(file_time, "%s/time_%03d_%03d.bin", path_time, combo_idx, rep_idx);
    }

    int M[K_SIZE + 1][X_SIZE + 2];
    float r, t = 0.0f, K[K_SIZE], a[K_SIZE];
    Concentration_t X[X_SIZE + 1];

    // Construir el estado inicial X a partir de X_base, sobreescribiendo
    // solo las moleculas correspondientes segun el modo.
    for (int i = 0; i < X_SIZE; i++) X[i] = X_base_int[i];
    X[X_SIZE] = X_base_int[X_SIZE];

    if (modo == "tbid") {
        // Control: solo se varia tBid, con el valor de ESE vector;
        // el resto de las moleculas queda igual que X_base.
        int idx = MOL_INDICES[TBID_POS_IN_VECTOR];
        X[idx] = (Concentration_t)round(max(0.0f, vec[TBID_POS_IN_VECTOR]));
    } else {
        // Combinacion completa: se sobreescriben las 12 moleculas con el vector.
        for (int j = 0; j < NUM_MOL_VECTOR; j++) {
            int idx = MOL_INDICES[j];
            X[idx] = (Concentration_t)round(max(0.0f, vec[j]));
        }
    }

    FILE *K_f = fopen("K.bin", "rb");
    FILE *M_f = fopen("M.bin", "rb");
    if (!K_f || !M_f) { fprintf(stderr, "No se pudo abrir K.bin o M.bin\n"); return 1; }
    fread(K, sizeof(float), K_SIZE, K_f);
    for (int i = 0; i < K_SIZE + 1; i++) fread(M[i], sizeof(int), X_SIZE + 2, M_f);
    fclose(K_f); fclose(M_f);

    FILE *f_conc = fopen(file_conc, "wb");
    FILE *f_time = fopen(file_time, "wb");
    if (!f_conc || !f_time) { fprintf(stderr, "No se pudo crear %s o %s\n", file_conc, file_time); return 1; }

    srand((unsigned int)(time(NULL) ^ (rep_idx * 1000003) ^ (combo_idx * 97) ^ getpid()));

    // --- Guardar estado inicial (t = 0) ---
    {
        float x_out[X_SIZE];
        for (int i = 0; i < X_SIZE; i++) x_out[i] = (float)X[i];
        fwrite(x_out, sizeof(float), X_SIZE, f_conc);
        fwrite(&t, sizeof(float), 1, f_time);
    }

    bool c3_saved = false;

    do {
        float Tao = 1000.0f, Taoi;
        int num_reaccion = 0;

        for (int i = 0; i < K_SIZE; i++) {
            randomreal(r, 0.0f, 1.0f);
            int x1 = M[i][X_SIZE] - 1, x2 = M[i][X_SIZE + 1] - 1;

            if (x1 >= 0 && x2 >= 0) a[i] = (float)X[x1] * (float)X[x2] * K[i];
            else if (x1 >= 0) a[i] = (float)X[x1] * K[i];
            else a[i] = K[i];

            if ((i == 41 || i == 42) && X[15] < BAX2_THRESHOLD) a[i] = 0.0f;

            if (a[i] > 0.0f) {
                Taoi = 1.0f / a[i] * logf(1.0f / r);
                if (Taoi < Tao) { Tao = Taoi; num_reaccion = i; }
            }
        }

        t += Tao;
        for (int j = 0; j < X_SIZE; j++) X[j] = max(0L, X[j] + M[num_reaccion][j]);

        // --- Guardar cuando C3 se vuelve distinto de cero (primera vez) ---
        if (!c3_saved && X[C3_INDEX] != 0) {
            float x_out[X_SIZE];
            for (int i = 0; i < X_SIZE; i++) x_out[i] = (float)X[i];
            fwrite(x_out, sizeof(float), X_SIZE, f_conc);
            fwrite(&t, sizeof(float), 1, f_time);
            c3_saved = true;
        }

    } while (X[C3_INDEX] < BAX2_THRESHOLD && t < 4500.0f);

    // --- Guardar estado final ---
    {
        float x_final[X_SIZE];
        for (int i = 0; i < X_SIZE; i++) x_final[i] = (float)X[i];
        fwrite(x_final, sizeof(float), X_SIZE, f_conc);
        fwrite(&t, sizeof(float), 1, f_time);
    }

    fclose(f_conc);
    fclose(f_time);
    return 0;
}
