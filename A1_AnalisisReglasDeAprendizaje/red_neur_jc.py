# %% imports

import math
import os
import sys
###########################################################
# %% Delimitar las clases de caracteres en el orden de aparición en el dataset

NOMBRES_CLASES = ["A", "B", "C", "D", "E", "J", "K"]
NUMERO_CLASES = len(NOMBRES_CLASES)
NUMERO_FILAS = 9
NUMERO_COLUMNAS = 7
NUMERO_PIXELES = NUMERO_FILAS * NUMERO_COLUMNAS
NUMERO_ENTRADAS = NUMERO_PIXELES + 1 # +1 para el sesgo

###########################################################
# %% Lectura y procesamiento de los datos

_base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
ruta_entrenamiento = os.path.join(_base_dir, "datos", "TRAIN.dat")
if not os.path.exists(ruta_entrenamiento):
    ruta_entrenamiento = os.path.join("A1_AnalisisReglasDeAprendizaje", "datos", "TRAIN.dat")

# Leer todas las lineas del archivo de texto
lineas_limpias = []
with open(ruta_entrenamiento, "r") as archivo:
    for linea in archivo:
        linea_sin_enter = linea.strip()
        if linea_sin_enter != "":
            lineas_limpias.append(linea_sin_enter)

# Calcular cuantas letras completas hay en el dataset

total_patrones = len(lineas_limpias) // NUMERO_FILAS

# Procesar cada letra una por una

lista_patrones = []

for p in range(total_patrones):
    # Identificar que letra es (A, B, C, D, E, J o K)
    indice_clase = p % NUMERO_CLASES
    nombre_letra = NOMBRES_CLASES[indice_clase]

    # Extraer los 63 pixeles de cada letra (9 filas x 7 columnas)
    pixeles = []
    lineas_de_esta_letra = []

    for r in range(NUMERO_FILAS):
        # Esta linea usa p * NUMERO_FILAS como salto de bloque para obtener la fila correcta al terminar de iterar sobre todas las filas de la letra actual (9).
        linea_actual = lineas_limpias[p * NUMERO_FILAS + r]
        lineas_de_esta_letra.append(linea_actual)
        # Convertir cada caracter de la linea en un valor bipolar: 1 para "#" o "@", -1 para "." o "o"
        for caracter in linea_actual:
            if caracter == "#" or caracter == "@":
                pixeles.append(1)
            elif caracter == "." or caracter == "o":
                pixeles.append(-1)

    # Agregar el sesgo (bias) x0 = 1 al inicio
    vector_x = [1] + pixeles

    # Crear el vector de salida deseado (target) para la letra actual
    vector_d = [-1] * NUMERO_CLASES
    vector_d[indice_clase] = 1

    # Guardar la información de este patrón
    lista_patrones.append({
        "id": p,
        "id_clase": indice_clase,
        "nombre_letra": nombre_letra,
        "vector_x": vector_x,
        "vector_d": vector_d,
        "lineas_de_esta_letra": lineas_de_esta_letra
    })
###########################################################
# %% Definición de operaciones neuronales elementales

# Crear la matriz de pesos W en ceros (7x64)
def inicializar_pesos(num_neuronas, num_entradas):
    matriz_w = []
    for j in range(num_neuronas):
        pesos_de_esta_neurona = []
        for i in range(num_entradas):
            pesos_de_esta_neurona.append(0.0)
        matriz_w.append(pesos_de_esta_neurona)
    return matriz_w

# Calcular la suma ponderada (h) para una neurona
def calcular_potencial(pesos_neurona, vector_x):
    h = 0.0
    for i in range(len(vector_x)):
        h = h+(pesos_neurona[i] * vector_x[i])
    return h

# Función de activación escalón bipolar (para la regla de Hebb)
def activacion_escalon(h, umbral=0.0):
    if h >= umbral:
        return 1.0
    else:
        return -1.0

# Función de activación de Tangente Hiperbólica
def activacion_tanh(h):
    return math.tanh(h)

# Derivada de la Tangente Hiperbólica (para la regla Delta)
def derivada_tanh(y):
    return 1.0 - (y ** 2)

###########################################################
# %% Definición de la función de  entrenamiento con regla de Hebb supervisada

def entrenar_hebb(patrones, alpha, max_epocas = 1000):
    # Se crea la matriz inicial con la función descrita anterior
    W = inicializar_pesos(NUMERO_CLASES, NUMERO_ENTRADAS)

    # Bucle de épocas
    for epoca in range(1, max_epocas + 1):
        errores_en_esta_epoca = 0

        # Recorrer cada uno de los 21 patrones y agarrar los vectores de las entradas y valores deseados
        for patron in patrones:
            vector_x = patron["vector_x"]
            vector_d = patron["vector_d"]

            # Evaluar cada una de las 7 neuronas 
            for j in range(NUMERO_CLASES):

                # Paso A: Calcular el potencial multiplicando la entrada (vector_x) por el peso correspondiente (Wj)
                h_j = calcular_potencial(W[j], vector_x)
                y_j = activacion_escalon(h_j)

                # Paso B: Calcular el error (deseado vs obtenido)
                error_j = vector_d[j] - y_j

                # Paso C: Si la neurona falló, corregir sus 64 pesos
                if error_j != 0.0:
                    errores_en_esta_epoca =+ 1
                    for i in range(NUMERO_ENTRADAS):
                        W[j][i] = W[j][i] + (alpha * error_j * vector_x[i])

        # Criterio de parada: Si no hubo error en la epoca termina
        if errores_en_esta_epoca == 0:
            print(f"el entrenamiento con hebb convergió con éxito en la época {epoca}.")
            return W, epoca

    # Criterio de parada a límite máximo
    print(f"el entrenamiento con hebb alcanzó el límite máximo de {max_epocas}.")
    return W, epoca

###########################################################
# %% Definición de la función de entrenamiento de aprendizaje Delta (descenso por gradiente)
def entrenar_delta(patrones, alpha, max_epocas=1000, tolerancia_mse=0.01):
    # Se crea la matriz inicial de pesos
    W = inicializar_pesos(NUMERO_CLASES, NUMERO_ENTRADAS)
    total_salidas = len(patrones) * NUMERO_CLASES

    # Bucle de épocas
    for epoca in range(1, max_epocas + 1):
        suma_error_cuadratico = 0.0

        # Recorrer cada uno de los patrones ya agarrar los vectores de entrada y valores deseados
        for patron in patrones:
            vector_x = patron["vector_x"]
            vector_d = patron["vector_d"]

            # Calcular el potencial en la suma ponderada de los pesos del vector de entrada (vector_x) por los pesos iniciales (W) y el resultado pasarlo por la función de activación de tangente hiperbólica.
            for j in range(NUMERO_CLASES):

                # Paso A: Calcular el potencial multiplicando la entrada (vector_x) por el peso correspondiente (Wj)
                h_j = calcular_potencial(W[j], vector_x)
                y_j = activacion_tanh(h_j)

                # Paso B: Calcular el error continuo y acumular el error cuadrático

                error_j = vector_d[j] - y_j
                suma_error_cuadratico = suma_error_cuadratico + (error_j ** 2)

                # Paso C: Derivada de tanh
                derivada = derivada_tanh(y_j)

                # Paso D: ajustar los 64 pesos con la regla delta
                factor_cambio = alpha * error_j * derivada
                for i in range(NUMERO_ENTRADAS):
                    W[j][i] = W[j][i] + (factor_cambio * vector_x[i])
        
        # Calcular el error cuadrático medio (MSE) de la época
        mse_epoca = suma_error_cuadratico / total_salidas

        if mse_epoca < tolerancia_mse:
            print(f"Delta convergió con éxito en la época {epoca} con MSE = {mse_epoca:.5f}!")
            return W, epoca, mse_epoca

    print(f"Delta alcanzó el límite máximo de {max_epocas} épocas. MSE final = {mse_epoca:.5f}")
    return W, epoca, mse_epoca

# %%
