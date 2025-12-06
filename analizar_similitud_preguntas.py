#!/usr/bin/env python3
"""
Script para analizar la similitud entre respuestas de modelos para cada pregunta.
Para cada pregunta, encuentra la respuesta más única (menor similitud promedio con las demás).
"""

import json
import argparse
import numpy as np
from typing import Dict, List, Tuple, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def cargar_respuestas(archivo: str) -> List[Dict]:
    """Carga las respuestas desde un archivo JSONL."""
    respuestas = []
    try:
        with open(archivo, 'r', encoding='utf-8') as f:
            for linea in f:
                linea = linea.strip()
                if linea:
                    respuestas.append(json.loads(linea))
        return respuestas
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {archivo}")
        return []
    except json.JSONDecodeError as e:
        print(f"Error al parsear JSON: {e}")
        return []


def obtener_respuestas_de_modelos(entrada: Dict) -> Dict[str, str]:
    """Extrae las respuestas de todos los modelos de una entrada."""
    respuestas = {}
    for key in entrada.keys():
        if key.startswith('respuesta_'):
            modelo = key.replace('respuesta_', '')
            if entrada[key] and entrada[key].strip():
                respuestas[modelo] = entrada[key]
    return respuestas


def calcular_embeddings(textos: List[str], modelo) -> np.ndarray:
    """Calcula los embeddings de una lista de textos."""
    if not textos:
        return np.array([])
    embeddings = modelo.encode(textos, show_progress_bar=False, convert_to_numpy=True)
    return embeddings


def encontrar_respuesta_mas_unica(respuestas_modelos: Dict[str, str], 
                                  embeddings: np.ndarray,
                                  nombres_modelos: List[str]) -> Tuple[str, float, int]:
    """
    Encuentra la respuesta con menor similitud promedio (más única).
    
    Returns:
        Tupla (nombre_modelo, similitud_promedio, indice)
    """
    if len(embeddings) < 2:
        # Si hay menos de 2 respuestas, no podemos comparar
        return nombres_modelos[0] if nombres_modelos else None, 0.0, 0
    
    # Calcular matriz de similitud
    similitudes = cosine_similarity(embeddings)
    
    n = len(embeddings)
    promedios_similitud = []
    
    for i in range(n):
        # Calcular promedio de similitud con todas las demás (excluyendo la misma)
        similitudes_con_otros = [similitudes[i][j] for j in range(n) if j != i]
        if similitudes_con_otros:
            promedio = np.mean(similitudes_con_otros)
        else:
            promedio = 0.0
        promedios_similitud.append(promedio)
    
    # Encontrar el índice con MENOR similitud promedio (más única)
    indice_min = np.argmin(promedios_similitud)
    modelo_mas_unico = nombres_modelos[indice_min]
    similitud_min = promedios_similitud[indice_min]
    
    return modelo_mas_unico, similitud_min, indice_min


def encontrar_respuesta_mas_similar(embeddings: np.ndarray, 
                                    indice_referencia: int,
                                    nombres_modelos: List[str]) -> Tuple[str, float]:
    """
    Encuentra la respuesta más similar a la respuesta de referencia.
    
    Returns:
        Tupla (nombre_modelo, similitud)
    """
    if len(embeddings) < 2:
        return nombres_modelos[0] if nombres_modelos else None, 0.0
    
    # Calcular matriz de similitud
    similitudes = cosine_similarity(embeddings)
    
    # Obtener similitudes con todas las demás respuestas
    similitudes_ref = similitudes[indice_referencia].copy()
    # Poner a -1 la similitud consigo mismo para no considerarla
    similitudes_ref[indice_referencia] = -1
    
    # Encontrar el índice de la respuesta más similar
    indice_mas_similar = np.argmax(similitudes_ref)
    modelo_mas_similar = nombres_modelos[indice_mas_similar]
    similitud_max = similitudes_ref[indice_mas_similar]
    
    return modelo_mas_similar, similitud_max


def procesar_pregunta(entrada: Dict, modelo_embeddings) -> Optional[Dict]:
    """
    Procesa una pregunta para encontrar la respuesta más única.
    
    Returns:
        Diccionario con el resultado o None si no hay suficientes respuestas
    """
    # Obtener respuestas de todos los modelos
    respuestas_modelos = obtener_respuestas_de_modelos(entrada)
    
    if len(respuestas_modelos) < 2:
        # Necesitamos al menos 2 respuestas para comparar
        return None
    
    nombres_modelos = list(respuestas_modelos.keys())
    textos_respuestas = [respuestas_modelos[modelo] for modelo in nombres_modelos]
    
    # Calcular embeddings
    embeddings = calcular_embeddings(textos_respuestas, modelo_embeddings)
    
    if len(embeddings) < 2:
        return None
    
    # Encontrar la respuesta más única
    modelo_mas_unico, similitud_promedio, indice_referencia = encontrar_respuesta_mas_unica(
        respuestas_modelos, embeddings, nombres_modelos
    )
    
    # Encontrar la respuesta más similar a la más única
    modelo_mas_similar, similitud_max = encontrar_respuesta_mas_similar(
        embeddings, indice_referencia, nombres_modelos
    )
    
    # Crear resultado en el formato solicitado: id, pregunta, categoría, y otra respuesta que marca
    resultado = {
        'id': entrada.get('id'),
        'question': entrada.get('question'),
        'category': entrada.get('category'),
        'otra_respuesta_marca': respuestas_modelos[modelo_mas_similar]
    }
    
    return resultado


def guardar_resultados(resultados: List[Dict], archivo_salida: str):
    """Guarda los resultados en un archivo JSONL."""
    with open(archivo_salida, 'w', encoding='utf-8') as f:
        for resultado in resultados:
            f.write(json.dumps(resultado, ensure_ascii=False) + '\n')
    print(f"Resultados guardados en {archivo_salida} ({len(resultados)} entradas)")


def main():
    """Función principal."""
    parser = argparse.ArgumentParser(
        description='Analiza la similitud entre respuestas de modelos para cada pregunta',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Analizar respuestas en español
  python analizar_similitud_preguntas.py --input respuestas_api/respuestas_spa.jsonl
  
  # Especificar archivo de salida
  python analizar_similitud_preguntas.py --input respuestas_api/respuestas_spa.jsonl --output similitud_respuestas.jsonl
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Archivo JSONL de entrada con las respuestas de los modelos'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Archivo JSONL de salida (default: similitud_respuestas.jsonl)'
    )
    
    args = parser.parse_args()
    
    # Generar nombre de archivo de salida si no se especifica
    if args.output is None:
        args.output = 'similitud_respuestas.jsonl'
    
    print(f"Cargando respuestas desde {args.input}...")
    respuestas = cargar_respuestas(args.input)
    
    if not respuestas:
        print("Error: No se pudieron cargar las respuestas")
        return
    
    print(f"Se cargaron {len(respuestas)} preguntas con respuestas")
    
    # Cargar modelo de embeddings
    print("\nCargando modelo de embeddings 'all-MiniLM-L6-v2'...")
    try:
        modelo_embeddings = SentenceTransformer('all-MiniLM-L6-v2')
    except Exception as e:
        print(f"Error al cargar el modelo: {e}")
        print("Instálalo con: pip install sentence-transformers")
        return
    
    # Procesar cada pregunta
    print("\nProcesando preguntas para encontrar respuestas más únicas...")
    resultados = []
    procesadas = 0
    omitidas = 0
    
    for i, entrada in enumerate(respuestas, 1):
        resultado = procesar_pregunta(entrada, modelo_embeddings)
        
        if resultado:
            resultados.append(resultado)
            procesadas += 1
        else:
            omitidas += 1
            print(f"  [{i}/{len(respuestas)}] Pregunta ID {entrada.get('id')}: omitida (menos de 2 respuestas disponibles)")
        
        if procesadas > 0 and procesadas % 50 == 0:
            print(f"  Procesadas {procesadas}/{len(respuestas)} preguntas...")
    
    if not resultados:
        print("\nError: No se pudieron procesar respuestas. Verifica que haya al menos 2 respuestas por pregunta.")
        return
    
    print(f"\n✓ Procesadas {procesadas} preguntas")
    if omitidas > 0:
        print(f"  Omitidas {omitidas} preguntas (menos de 2 respuestas)")
    
    # Guardar resultados
    print(f"\nGuardando resultados en {args.output}...")
    guardar_resultados(resultados, args.output)
    
    print("\n¡Análisis completado!")
    print(f"Total de preguntas analizadas: {len(resultados)}")


if __name__ == '__main__':
    main()
