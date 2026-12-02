#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
Tecnologías para Redes Neuronales Artificiales (TRNA)
Doctorado en Ciencias de la Computación — Universidad Veracruzana
Tarea 2: Análisis con Reglas de Aprendizaje (Hebb Supervisado vs Regla Delta)
Estudiante: Juan Carlos Venegas Aburto
Profesor: Dr. Saúl Domínguez Isidro
=============================================================================

Este script implementa desde cero (sin bibliotecas de caja negra) dos variantes
de aprendizaje para una red neuronal artificial de una capa:
1. Regla de Hebb Supervisada (con corrección de error y activación escalón bipolar).
2. Regla Delta / Adaline (descenso por gradiente continuo con función tanh).

Problema:
Clasificación de 7 caracteres tipográficos (A, B, C, D, E, J, K) representados
en matrices de 9 filas x 7 columnas (63 píxeles). Cada patrón incluye además
un sesgo (bias) x0 = +1.0, formando un vector de entrada de 64 dimensiones.
Se dispone de 3 variantes por carácter (21 patrones de entrenamiento en TRAIN.dat)
y 21 patrones correspondientes con ruido severo en TEST.dat.
"""

import math
import os
import sys

# Clases de caracteres en el orden exacto del dataset
NOMBRES_CLASES = ["A", "B", "C", "D", "E", "J", "K"]
NUM_CLASES = len(NOMBRES_CLASES)     # 7 neuronas de salida
NUM_FILAS = 9                        # 9 filas por carácter
NUM_COLUMNAS = 7                     # 7 columnas por carácter
NUM_PIXELES = NUM_FILAS * NUM_COLUMNAS  # 63 píxeles
NUM_ENTRADAS = NUM_PIXELES + 1       # 64 entradas (x0 = bias + 63 píxeles)


# =============================================================================
# 1. LECTURA Y PREPROCESAMIENTO DE DATOS
# =============================================================================
def cargar_patrones(ruta_archivo, es_prueba=False):
    """
    Lee los archivos TRAIN.dat o TEST.dat y construye los vectores de entrada
    y las etiquetas bipolares deseadas.
    
    Interpretación de caracteres:
    - En TRAIN.dat:
        '#' -> Píxel activo / trazo (Tinta)        -> Valor numérico: +1.0
        '.' -> Píxel inactivo / fondo (Espacio)   -> Valor numérico: -1.0
    - En TEST.dat (patrones con ruido sal y pimienta):
        '#' -> Tinta original preservada          -> Valor numérico: +1.0
        '@' -> Ruido tipo sal (píxel fondo -> tinta)-> Valor numérico: +1.0
        '.' -> Fondo original preservado           -> Valor numérico: -1.0
        'o' -> Ruido tipo pimienta (tinta -> fondo)-> Valor numérico: -1.0
    
    Cada patrón se expande a un vector X de longitud 64:
        X = [x_0 = 1.0 (sesgo), x_1, x_2, ..., x_63]
        
    Vector objetivo deseado D (bipolar ortogonal, longitud 7):
        D[j] = +1.0 si j corresponde a la clase real.
        D[j] = -1.0 para todas las demás clases.
    """
    if not os.path.exists(ruta_archivo):
        raise FileNotFoundError(f"No se encontró el archivo: {ruta_archivo}")
        
    with open(ruta_archivo, "r", encoding="utf-8") as f:
        lineas = [line.strip() for line in f if line.strip()]
        
    if len(lineas) % NUM_FILAS != 0:
        raise ValueError(f"El número de líneas ({len(lineas)}) no es múltiplo de {NUM_FILAS}.")
        
    num_patrones = len(lineas) // NUM_FILAS
    patrones = []
    
    for p in range(num_patrones):
        clase_idx = p % NUM_CLASES
        variacion = (p // NUM_CLASES) + 1
        nombre_patron = f"{NOMBRES_CLASES[clase_idx]}{variacion}"
        
        # Extracción y decodificación de píxeles
        pixeles = []
        filas_ascii = []
        for r in range(NUM_FILAS):
            linea = lineas[p * NUM_FILAS + r]
            filas_ascii.append(linea)
            for ch in linea:
                if ch in ('#', '@'):
                    pixeles.append(1.0)
                elif ch in ('.', 'o'):
                    pixeles.append(-1.0)
                else:
                    raise ValueError(f"Símbolo desconocido '{ch}' en el patrón {nombre_patron}, fila {r}.")
                    
        # Entrada con sesgo x0 = 1.0 al inicio
        vector_x = [1.0] + pixeles
        
        # Vector objetivo bipolar ortogonal
        vector_d = [-1.0] * NUM_CLASES
        vector_d[clase_idx] = 1.0
        
        patrones.append({
            "id": p,
            "nombre": nombre_patron,
            "clase_idx": clase_idx,
            "caracter": NOMBRES_CLASES[clase_idx],
            "variacion": variacion,
            "x": vector_x,
            "d": vector_d,
            "ascii": filas_ascii
        })
        
    return patrones


def imprimir_patron_ascii(patron, titulo=""):
    """Imprime la representación visual en terminal de un patrón 9x7."""
    print(f"\n--- {titulo or patron['nombre']} (Clase: {patron['caracter']}, Var: {patron['variacion']}) ---")
    for fila in patron["ascii"]:
        print(f"  {fila}")


# =============================================================================
# 2. OPERACIONES NEURONALES ELEMENTALES (SIN CAJAS NEGRAS)
# =============================================================================
def inicializar_pesos(num_neuronas=NUM_CLASES, num_entradas=NUM_ENTRADAS, valor_inicial=0.0):
    """
    Crea la matriz de pesos sinápticos W de tamaño [num_neuronas x num_entradas].
    W[j][i] representa el peso sináptico que conecta la entrada i con la neurona j.
    Se inicializa típicamente en 0.0 para Hebb y Delta.
    """
    return [[valor_inicial for _ in range(num_entradas)] for _ in range(num_neuronas)]


def calcular_potencial_postsinaptico(pesos_neurona, vector_x):
    """
    Calcula el potencial neto (Net_j) de la neurona mediante la suma ponderada:
        h_j = sum_{i=0}^{N-1} (w_{j,i} * x_i) = w_{j,0} * 1.0 + sum_{i=1}^{N-1} (w_{j,i} * x_i)
    """
    h = 0.0
    for i in range(len(vector_x)):
        h += pesos_neurona[i] * vector_x[i]
    return h


def activacion_escalon_bipolar(h, umbral=0.0):
    """
    Función de activación escalón bipolar (Signum):
        y = +1.0 si h >= umbral
        y = -1.0 si h < umbral
    """
    return 1.0 if h >= umbral else -1.0


def activacion_tanh(h):
    """
    Función de activación continua simétrica: Tangente Hiperbólica.
        y = tanh(h) = (e^h - e^-h) / (e^h + e^-h) in (-1.0, 1.0)
    """
    # math.tanh maneja numéricamente la estabilidad ante valores grandes de h
    return math.tanh(h)


def derivada_tanh(y):
    """
    Derivada de la tangente hiperbólica en función de su propia salida:
        f'(h) = 1.0 - tanh^2(h) = 1.0 - y^2
    """
    return 1.0 - (y * y)


# =============================================================================
# 3. ENTRENAMIENTO CON REGLA DE HEBB SUPERVISADA
# =============================================================================
def entrenar_hebb(patrones_entrenamiento, alpha, max_epocas=1000):
    """
    Entrena la red utilizando la Regla de Hebb Supervisada con corrección de error.
    
    Regla de actualización:
        w_{j,i}(t+1) = w_{j,i}(t) + alpha * x_i * (d_j - y_j)
        
    donde y_j = escalon_bipolar(h_j) in {-1.0, +1.0}.
    
    Criterio de convergencia:
        Una época completa sin un solo error de clasificación (error == 0).
    """
    W = inicializar_pesos(num_neuronas=NUM_CLASES, num_entradas=NUM_ENTRADAS, valor_inicial=0.0)
    
    for epoca in range(1, max_epocas + 1):
        errores_en_epoca = 0
        
        for patron in patrones_entrenamiento:
            x = patron["x"]
            d = patron["d"]
            
            for j in range(NUM_CLASES):
                # 1. Propagación hacia adelante
                h_j = calcular_potencial_postsinaptico(W[j], x)
                y_j = activacion_escalon_bipolar(h_j)
                
                # 2. Cálculo del error discreto
                error_j = d[j] - y_j  # Puede ser -2, 0, o +2
                
                # 3. Ajuste de pesos si hubo error
                if error_j != 0.0:
                    errores_en_epoca += 1
                    for i in range(NUM_ENTRADAS):
                        W[j][i] += alpha * error_j * x[i]
                        
        # Si no hubo errores en ningún patrón durante toda la época, la red convergió
        if errores_en_epoca == 0:
            return W, epoca, True
            
    return W, max_epocas, False


# =============================================================================
# 4. ENTRENAMIENTO CON REGLA DELTA (DESCENSO POR GRADIENTE)
# =============================================================================
def entrenar_delta(patrones_entrenamiento, alpha, max_epocas=1000, mse_tolerancia=0.01):
    """
    Entrena la red utilizando la Regla Delta continua (LMS / Descenso por Gradiente).
    
    Función de costo (Error Cuadrático Medio por patrón):
        E = 0.5 * sum_{j=0}^{6} (d_j - y_j)^2, con y_j = tanh(h_j)
        
    Gradiente respecto al peso w_{j,i}:
        dE/dw_{j,i} = -(d_j - y_j) * (1 - y_j^2) * x_i
        
    Regla de actualización:
        w_{j,i}(t+1) = w_{j,i}(t) + alpha * (d_j - y_j) * (1 - y_j^2) * x_i
        
    Criterio de convergencia:
        MSE promedio por neurona < mse_tolerancia, o se alcanza max_epocas.
    """
    W = inicializar_pesos(num_neuronas=NUM_CLASES, num_entradas=NUM_ENTRADAS, valor_inicial=0.0)
    num_patrones = len(patrones_entrenamiento)
    
    for epoca in range(1, max_epocas + 1):
        suma_error_cuadratico = 0.0
        
        for patron in patrones_entrenamiento:
            x = patron["x"]
            d = patron["d"]
            
            for j in range(NUM_CLASES):
                # 1. Propagación continua
                h_j = calcular_potencial_postsinaptico(W[j], x)
                y_j = activacion_tanh(h_j)
                
                # 2. Error continuo y acumulación de MSE
                error_j = d[j] - y_j
                suma_error_cuadratico += error_j * error_j
                
                # 3. Derivada de la función de activación
                df_j = derivada_tanh(y_j)
                
                # 4. Actualización del peso
                delta_w = alpha * error_j * df_j
                for i in range(NUM_ENTRADAS):
                    W[j][i] += delta_w * x[i]
                    
        # Error Cuadrático Medio total por salida en la época
        mse_epoca = suma_error_cuadratico / (num_patrones * NUM_CLASES)
        
        if mse_epoca < mse_tolerancia:
            return W, epoca, True, mse_epoca
            
    return W, max_epocas, False, mse_epoca


# =============================================================================
# 5. FASE DE PRUEBA Y EVALUACIÓN
# =============================================================================
def evaluar_red(W, patrones_prueba, usar_argmax=True):
    """
    Evalúa la red neuronal entrenada sobre el conjunto de prueba con ruido.
    
    Criterios de clasificación:
    1. Winner-Take-All / Argmax (usar_argmax=True):
       Se selecciona la neurona con el potencial postsináptico h_j más alto.
    2. Coincidencia Bipolar Exacta (usar_argmax=False):
       Se requiere que la neurona ganadora tenga y_j = +1 y todas las demás y_k = -1.
       
    Retorna:
    - total_reconocidos: int
    - porcentaje_reconocidos: float
    - lista_no_reconocidos: list[str] (nombres de los caracteres fallados)
    - predicciones_detalladas: list[dict]
    """
    total_reconocidos = 0
    lista_no_reconocidos = []
    detalles = []
    
    for patron in patrones_prueba:
        x = patron["x"]
        clase_real = patron["clase_idx"]
        nombre = patron["nombre"]
        
        # Calcular potenciales para las 7 neuronas
        potenciales = [calcular_potencial_postsinaptico(W[j], x) for j in range(NUM_CLASES)]
        
        if usar_argmax:
            # La neurona con mayor excitación gana
            pred_idx = 0
            max_val = potenciales[0]
            for j in range(1, NUM_CLASES):
                if potenciales[j] > max_val:
                    max_val = potenciales[j]
                    pred_idx = j
            es_correcto = (pred_idx == clase_real)
        else:
            # Verificación exacta por umbral bipolar (h_j >= 0 -> +1, h_j < 0 -> -1)
            salidas_bipolares = [1.0 if h >= 0.0 else -1.0 for h in potenciales]
            es_correcto = (salidas_bipolares == patron["d"])
            pred_idx = max(range(NUM_CLASES), key=lambda j: potenciales[j])
            
        if es_correcto:
            total_reconocidos += 1
        else:
            lista_no_reconocidos.append(nombre)
            
        detalles.append({
            "patron": nombre,
            "clase_real": NOMBRES_CLASES[clase_real],
            "clase_pred": NOMBRES_CLASES[pred_idx],
            "correcto": es_correcto,
            "potenciales": potenciales
        })
        
    num_total = len(patrones_prueba)
    porcentaje = (total_reconocidos / num_total) * 100.0 if num_total > 0 else 0.0
    
    return total_reconocidos, porcentaje, lista_no_reconocidos, detalles


# =============================================================================
# 6. EXPERIMENTACIÓN Y GENERACIÓN DE TABLAS OFICIALES
# =============================================================================
def ejecutar_experimento_completo(ruta_train="datos/TRAIN.dat", ruta_test="datos/TEST.dat"):
    """
    Ejecuta el protocolo experimental completo requerido en Consigna.md:
    - 5 tasas de aprendizaje para Hebb
    - 5 tasas de aprendizaje para Delta
    - Genera las tablas comparativas con épocas, aciertos, porcentajes y errores.
    """
    print("=" * 80)
    print(" CARGANDO CONJUNTOS DE DATOS (TRAIN y TEST)")
    print("=" * 80)
    train_pats = cargar_patrones(ruta_train)
    test_pats = cargar_patrones(ruta_test, es_prueba=True)
    print(f"[OK] Patrones de entrenamiento cargados: {len(train_pats)} (7 letras x 3 variantes)")
    print(f"[OK] Patrones de prueba ruidosos cargados: {len(test_pats)} (7 letras x 3 variantes)")
    
    # 5 tasas de aprendizaje seleccionadas estratégicamente
    alphas = [0.001, 0.010, 0.050, 0.200, 0.500]
    
    # -------------------------------------------------------------------------
    # TABLA 1: REGLA DE HEBB SUPERVISADA
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(" TABLA 1: RESULTADOS CON REGLA DE HEBB SUPERVISADA (Activación Escalón Bipolar)")
    print("=" * 80)
    print(f"{'Tasa α':<8} | {'Épocas':<8} | {'Reconocidos':<12} | {'Porcentaje':<12} | {'Caracteres No Reconocidos'}")
    print("-" * 80)
    
    resultados_hebb = []
    for a in alphas:
        W, epocas, convergio = entrenar_hebb(train_pats, alpha=a, max_epocas=1000)
        rec, pct, no_rec, _ = evaluar_red(W, test_pats)
        no_rec_str = ", ".join(no_rec) if no_rec else "Ninguno (100% de reconocimiento)"
        print(f"α = {a:<5.3f} | {epocas:<8d} | {rec:>2d}/21       | {pct:>6.2f}%     | {no_rec_str}")
        resultados_hebb.append({
            "alpha": a,
            "epocas": epocas,
            "reconocidos": rec,
            "porcentaje": pct,
            "no_reconocidos": no_rec_str
        })
        
    # -------------------------------------------------------------------------
    # TABLA 2: REGLA DELTA (LMS / GRADIENTE DESCENDENTE)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(" TABLA 2: RESULTADOS CON REGLA DELTA (Activación Tangente Hiperbólica Continua)")
    print("=" * 80)
    print(f"{'Tasa α':<8} | {'Épocas':<8} | {'Reconocidos':<12} | {'Porcentaje':<12} | {'Caracteres No Reconocidos'}")
    print("-" * 80)
    
    resultados_delta = []
    for a in alphas:
        W, epocas, convergio, mse = entrenar_delta(train_pats, alpha=a, max_epocas=1000, mse_tolerancia=0.01)
        rec, pct, no_rec, _ = evaluar_red(W, test_pats)
        no_rec_str = ", ".join(no_rec) if no_rec else "Ninguno (100% de reconocimiento)"
        print(f"α = {a:<5.3f} | {epocas:<8d} | {rec:>2d}/21       | {pct:>6.2f}%     | {no_rec_str}")
        resultados_delta.append({
            "alpha": a,
            "epocas": epocas,
            "reconocidos": rec,
            "porcentaje": pct,
            "no_reconocidos": no_rec_str,
            "mse": mse
        })
        
    print("=" * 80)
    return resultados_hebb, resultados_delta


if __name__ == "__main__":
    # Ajuste de rutas para ejecutarse directamente desde Tarea_2 o la raíz
    directorio_actual = os.path.dirname(os.path.abspath(__file__))
    ruta_train = os.path.join(directorio_actual, "datos", "TRAIN.dat")
    ruta_test = os.path.join(directorio_actual, "datos", "TEST.dat")
    
    if not os.path.exists(ruta_train):
        ruta_train = "Tarea_2/datos/TRAIN.dat"
        ruta_test = "Tarea_2/datos/TEST.dat"
        
    ejecutar_experimento_completo(ruta_train, ruta_test)
