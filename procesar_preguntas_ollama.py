#!/usr/bin/env python3
"""
Script para procesar preguntas en paralelo usando múltiples modelos de IA de Ollama.
Envía cada pregunta a todos los modelos y agrega las respuestas al JSON.

Modelos soportados (Ollama):
- gpt-oss:120b-cloud
- deepseek-v3.1:671b-cloud
- gemma3:27b
"""

import json
import asyncio
import argparse
import aiohttp
import os
import glob
from typing import Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor


# Configuración de modelos de Ollama
MODELOS = {
    'gptoss': {
        'nombre': 'gpt-oss:120b-cloud',
        'tipo': 'ollama',
        'cloud': True
    },
    'deepseek': {
        'nombre': 'deepseek-v3.1:671b-cloud',
        'tipo': 'ollama',
        'cloud': True
    },
    'gemma': {
        'nombre': 'gemma3:27b',
        'tipo': 'ollama',
        'cloud': False
    }
}

# URL base de Ollama (por defecto localhost:11434)
OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')


def cargar_preguntas(archivo: str = 'preguntas.jsonl', limite: Optional[int] = None) -> List[Dict]:
    """Carga las preguntas desde el archivo JSONL.
    
    Args:
        archivo: Ruta al archivo JSONL con las preguntas
        limite: Número máximo de preguntas a cargar (None = todas)
    
    Returns:
        Lista de diccionarios con las preguntas
    """
    preguntas = []
    try:
        with open(archivo, 'r', encoding='utf-8') as f:
            for linea in f:
                linea = linea.strip()
                if linea:
                    preguntas.append(json.loads(linea))
                    if limite and len(preguntas) >= limite:
                        break
        return preguntas
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {archivo}")
        return []


async def consultar_ollama(pregunta: str, modelo: str, session: aiohttp.ClientSession, reintentos: int = 2) -> Optional[str]:
    """Consulta un modelo de Ollama usando la API HTTP.
    
    Args:
        pregunta: Texto de la pregunta
        modelo: Nombre del modelo de Ollama
        session: Sesión de aiohttp para hacer la petición
        reintentos: Número de reintentos en caso de timeout (default: 2)
    
    Returns:
        Respuesta del modelo o None si hay error
    """
    # Timeout de 10 minutos (600 segundos) - suficiente para la mayoría de casos
    timeout_total = 600
    
    for intento in range(reintentos + 1):
        try:
            # Usar la API de chat que es más estable
            url = f"{OLLAMA_BASE_URL}/api/chat"
            payload = {
                "model": modelo,
                "messages": [
                    {
                        "role": "user",
                        "content": pregunta
                    }
                ],
                "stream": False,
            "options": {
                "temperature": 0.7,
                "num_predict": 500  # Reducido para respuestas más rápidas
            }
            }
            
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=timeout_total)) as response:
                if response.status == 200:
                    # Intentar leer como JSON primero
                    content_type = response.headers.get('Content-Type', '')
                    if 'application/json' in content_type:
                        data = await response.json()
                        # La API de chat devuelve la respuesta en message.content
                        if 'message' in data and 'content' in data['message']:
                            return data['message']['content'].strip()
                        # Fallback: buscar 'response' por si acaso
                        return data.get('response', '').strip()
                    else:
                        # Si no es JSON, intentar leer como texto y parsear manualmente
                        text_response = await response.text()
                        try:
                            # Intentar parsear como JSON aunque el Content-Type no lo indique
                            data = json.loads(text_response)
                            if 'message' in data and 'content' in data['message']:
                                return data['message']['content'].strip()
                            return data.get('response', '').strip()
                        except json.JSONDecodeError:
                            # Si no es JSON válido, puede ser un error en texto plano
                            print(f"Error en {modelo}: Respuesta no es JSON válido: {text_response[:200]}")
                            return None
                else:
                    error_text = await response.text()
                    print(f"Error en {modelo}: HTTP {response.status} - {error_text[:200]}")
                    return None
        except asyncio.TimeoutError:
            if intento < reintentos:
                print(f"Timeout en {modelo} (intento {intento + 1}/{reintentos + 1}), reintentando...")
                await asyncio.sleep(2)  # Esperar 2 segundos antes de reintentar
                continue
            else:
                print(f"Error en {modelo}: Timeout esperando respuesta después de {reintentos + 1} intentos")
                return None
        except aiohttp.ClientError as e:
            if intento < reintentos:
                print(f"Error de conexión en {modelo} (intento {intento + 1}/{reintentos + 1}), reintentando...")
                await asyncio.sleep(2)
                continue
            else:
                print(f"Error en {modelo} (cliente): {e}")
                return None
        except Exception as e:
            print(f"Error en {modelo}: {e}")
            return None
    
    return None


async def consultar_gptoss_ollama(pregunta: str, session: aiohttp.ClientSession) -> Optional[str]:
    """Consulta GPT-OSS usando Ollama."""
    return await consultar_ollama(pregunta, MODELOS['gptoss']['nombre'], session)


async def consultar_deepseek_ollama(pregunta: str, session: aiohttp.ClientSession) -> Optional[str]:
    """Consulta DeepSeek v3.1 usando Ollama."""
    return await consultar_ollama(pregunta, MODELOS['deepseek']['nombre'], session)


async def consultar_gemma_ollama(pregunta: str, session: aiohttp.ClientSession) -> Optional[str]:
    """Consulta Gemma3 usando Ollama."""
    return await consultar_ollama(pregunta, MODELOS['gemma']['nombre'], session)


async def procesar_pregunta(pregunta_data: Dict, session: aiohttp.ClientSession) -> Dict:
    """Procesa una pregunta enviándola a los 3 modelos en paralelo."""
    pregunta = pregunta_data['question']
    resultado = pregunta_data.copy()
    
    # Diccionario para mapear nombres de modelos a funciones
    funciones_modelos = {
        'gptoss': consultar_gptoss_ollama,
        'deepseek': consultar_deepseek_ollama,
        'gemma': consultar_gemma_ollama
    }
    
    # Inicializar todas las respuestas como None
    for modelo_key in MODELOS.keys():
        resultado[f'respuesta_{modelo_key}'] = None
    
    # Mostrar qué modelos se están ejecutando
    nombres_modelos = [MODELOS[key]['nombre'] for key in MODELOS.keys()]
    print(f"    Ejecutando 3 modelos en paralelo: {', '.join(nombres_modelos)}...")
    
    # Crear todas las tareas para ejecutarlas en paralelo
    tareas = [funciones_modelos[key](pregunta, session) for key in MODELOS.keys()]
    
    # Ejecutar todos los modelos en paralelo
    try:
        respuestas = await asyncio.wait_for(
            asyncio.gather(*tareas, return_exceptions=True),
            timeout=600  # Timeout de 10 minutos
        )
    except asyncio.TimeoutError:
        print(f"    ✗ Timeout esperando respuestas")
        respuestas = [None] * len(MODELOS)
    
    # Guardar respuestas y mostrar resultado
    estados = []
    for i, (modelo_key, respuesta) in enumerate(zip(MODELOS.keys(), respuestas)):
        respuesta_ok = respuesta is not None and not isinstance(respuesta, Exception)
        resultado[f'respuesta_{modelo_key}'] = respuesta if respuesta_ok else None
        
        nombre_modelo = MODELOS[modelo_key]['nombre']
        estado = f"✓ {nombre_modelo}" if respuesta_ok else f"✗ {nombre_modelo}"
        estados.append(estado)
    
    print(f"    {' | '.join(estados)}")
    
    return resultado


async def procesar_todas_las_preguntas(preguntas: List[Dict], 
                                       archivo_salida: str, resultados_existentes: Dict[int, Dict]) -> List[Dict]:
    """Procesa todas las preguntas con guardado incremental.
    
    Args:
        preguntas: Lista de preguntas a procesar
        archivo_salida: Archivo donde guardar los resultados
        resultados_existentes: Diccionario con resultados ya procesados (id -> resultado)
    
    Returns:
        Lista con todos los resultados (existentes + nuevos)
    """
    resultados = []
    
    # Filtrar preguntas ya procesadas
    preguntas_pendientes = [p for p in preguntas if p.get('id') not in resultados_existentes]
    preguntas_ya_procesadas = len(preguntas) - len(preguntas_pendientes)
    
    if preguntas_ya_procesadas > 0:
        print(f"Se encontraron {preguntas_ya_procesadas} preguntas ya procesadas. Continuando desde la pregunta {preguntas_ya_procesadas + 1}...")
        # Agregar resultados existentes a la lista
        for pregunta in preguntas:
            if pregunta.get('id') in resultados_existentes:
                resultados.append(resultados_existentes[pregunta.get('id')])
    
    if not preguntas_pendientes:
        print("Todas las preguntas ya están procesadas.")
        return resultados
    
    # Procesar preguntas pendientes
    print(f"Procesando {len(preguntas_pendientes)} preguntas pendientes...")
    
    # Procesar en lotes más grandes para mejor paralelización
    # Como procesamos modelos en batches de 2, podemos procesar más preguntas en paralelo
    batch_size = 10
    archivo_temporal = archivo_salida + '.tmp'
    
    # Si hay resultados existentes, usar archivo temporal para nuevos resultados
    # Si no hay resultados existentes, usar el archivo de salida directamente
    archivo_guardado = archivo_temporal if resultados_existentes else archivo_salida
    
    # Si usamos archivo temporal, limpiarlo primero
    if archivo_guardado == archivo_temporal and os.path.exists(archivo_temporal):
        os.remove(archivo_temporal)
    
    # Crear sesión HTTP para todas las peticiones
    async with aiohttp.ClientSession() as session:
        total_preguntas = len(preguntas_pendientes)
        for i, pregunta_data in enumerate(preguntas_pendientes, 1):
            pregunta_num = preguntas_ya_procesadas + i
            pregunta_id = pregunta_data.get('id', '?')
            pregunta_texto = pregunta_data.get('question', '')[:50] + '...' if len(pregunta_data.get('question', '')) > 50 else pregunta_data.get('question', '')
            
            print(f"\n[{pregunta_num}/{len(preguntas)}] Procesando pregunta ID {pregunta_id}...")
            print(f"  Pregunta: {pregunta_texto}")
            
            try:
                resultado = await procesar_pregunta(pregunta_data, session)
                
                # Guardar inmediatamente
                resultados.append(resultado)
                guardar_resultado_individual(resultado, archivo_guardado)
                
                # Mostrar resumen de respuestas obtenidas
                respuestas_ok = sum(1 for key in MODELOS.keys() if resultado.get(f'respuesta_{key}') is not None)
                print(f"  ✓ Pregunta {pregunta_id} completada ({respuestas_ok}/{len(MODELOS)} modelos respondieron)")
                
            except Exception as e:
                print(f"  ✗ Error procesando pregunta {pregunta_id}: {e}")
                # Crear resultado vacío para mantener consistencia
                resultado_error = pregunta_data.copy()
                for modelo_key in MODELOS.keys():
                    resultado_error[f'respuesta_{modelo_key}'] = None
                resultados.append(resultado_error)
                guardar_resultado_individual(resultado_error, archivo_guardado)
    
    return resultados


def cargar_resultados_existentes(archivo_salida: str) -> Dict[int, Dict]:
    """Carga resultados existentes desde un archivo JSONL.
    
    Returns:
        Diccionario con id de pregunta como clave y resultado completo como valor
    """
    resultados_existentes = {}
    try:
        if os.path.exists(archivo_salida):
            with open(archivo_salida, 'r', encoding='utf-8') as f:
                for linea in f:
                    linea = linea.strip()
                    if linea:
                        resultado = json.loads(linea)
                        if 'id' in resultado:
                            resultados_existentes[resultado['id']] = resultado
        return resultados_existentes
    except Exception as e:
        print(f"Advertencia: Error al cargar resultados existentes: {e}")
        return {}


def guardar_resultado_individual(resultado: Dict, archivo_salida: str):
    """Guarda un resultado individual en el archivo JSONL (append)."""
    try:
        with open(archivo_salida, 'a', encoding='utf-8') as f:
            f.write(json.dumps(resultado, ensure_ascii=False) + '\n')
    except Exception as e:
        print(f"Error al guardar resultado: {e}")


def guardar_resultados(resultados: List[Dict], archivo_salida: str = 'preguntas_con_respuestas.jsonl'):
    """Guarda los resultados en un archivo JSONL."""
    with open(archivo_salida, 'w', encoding='utf-8') as f:
        for resultado in resultados:
            f.write(json.dumps(resultado, ensure_ascii=False) + '\n')
    print(f"Resultados guardados en {archivo_salida}")


async def procesar_dataset(dataset: str, limite: Optional[int] = None, 
                          salida: Optional[str] = None):
    """Procesa un dataset individual.
    
    Args:
        dataset: Ruta al archivo JSONL con las preguntas
        limite: Número máximo de preguntas a procesar (None = todas)
        salida: Ruta al archivo de salida (None = auto-generado)
    """
    print(f"\n{'='*60}")
    print(f"Procesando: {dataset}")
    print(f"{'='*60}")
    print(f"Cargando preguntas desde {dataset}...")
    preguntas = cargar_preguntas(dataset, limite)
    
    if not preguntas:
        print(f"Error: No se pudieron cargar las preguntas de {dataset}")
        return
    
    # Generar nombre de archivo de salida si no se especifica
    if salida is None:
        # Crear carpeta respuestas si no existe
        carpeta_respuestas = 'respuestas'
        if not os.path.exists(carpeta_respuestas):
            os.makedirs(carpeta_respuestas)
        
        # Extraer nombre del archivo sin la ruta
        nombre_archivo = os.path.basename(dataset)
        # Cambiar "preguntas" por "respuestas" y asegurar que termine en "_ollama.jsonl"
        nombre_base = nombre_archivo.replace('.jsonl', '').replace('preguntas_', 'respuestas_')
        if limite:
            salida = os.path.join(carpeta_respuestas, f'{nombre_base}_ollama_limit{limite}.jsonl')
        else:
            salida = os.path.join(carpeta_respuestas, f'{nombre_base}_ollama.jsonl')
    
    # Cargar resultados existentes si el archivo ya existe
    print(f"Verificando progreso existente en {salida}...")
    resultados_existentes = cargar_resultados_existentes(salida)
    
    if resultados_existentes:
        print(f"Se encontraron {len(resultados_existentes)} resultados previos. Continuando desde donde se quedó...")
    
    if limite:
        print(f"Procesando {len(preguntas)} preguntas (limitado a {limite}) con {len(MODELOS)} modelos de Ollama...")
    else:
        print(f"Procesando {len(preguntas)} preguntas con {len(MODELOS)} modelos de Ollama...")
    
    # Procesar preguntas (guardará incrementalmente)
    resultados = await procesar_todas_las_preguntas(preguntas, salida, resultados_existentes)
    
    # Si había resultados existentes, combinar archivo temporal con resultados existentes
    archivo_temporal = salida + '.tmp'
    if resultados_existentes and os.path.exists(archivo_temporal):
        print("Combinando resultados nuevos con existentes...")
        # Ordenar resultados por ID antes de guardar
        resultados_ordenados = sorted(resultados, key=lambda x: x.get('id', 0))
        # Reescribir archivo completo con todos los resultados en orden
        guardar_resultados(resultados_ordenados, salida)
        # Eliminar archivo temporal
        os.remove(archivo_temporal)
    elif resultados_existentes:
        # Si había resultados existentes pero no se procesaron nuevos, ordenar y guardar
        resultados_ordenados = sorted(resultados, key=lambda x: x.get('id', 0))
        guardar_resultados(resultados_ordenados, salida)
    
    print(f"✓ Dataset completado: {len(resultados)} resultados guardados en {salida}")


async def main(carpeta_origen: str = 'origen', limite: Optional[int] = None, 
               dataset_especifico: Optional[str] = None):
    """Función principal que procesa todos los datasets de la carpeta origen en serie.
    
    Args:
        carpeta_origen: Carpeta donde están los datasets (default: 'origen')
        limite: Número máximo de preguntas a procesar por dataset (None = todas)
        dataset_especifico: Si se especifica, solo procesa ese dataset
    """
    print(f"Usando Ollama en: {OLLAMA_BASE_URL}")
    
    # Buscar todos los archivos JSONL en la carpeta origen
    if dataset_especifico:
        # Si se especifica un dataset, procesar solo ese
        if os.path.exists(dataset_especifico):
            datasets = [dataset_especifico]
        else:
            # Intentar buscarlo en la carpeta origen
            ruta_completa = os.path.join(carpeta_origen, dataset_especifico)
            if os.path.exists(ruta_completa):
                datasets = [ruta_completa]
            else:
                print(f"Error: No se encontró el dataset {dataset_especifico}")
                return
    else:
        # Buscar todos los archivos JSONL en la carpeta origen
        patron = os.path.join(carpeta_origen, '*.jsonl')
        datasets = sorted(glob.glob(patron))
        
        if not datasets:
            print(f"Error: No se encontraron archivos JSONL en la carpeta '{carpeta_origen}'")
            return
    
    print(f"\n{'='*60}")
    print(f"PROCESANDO {len(datasets)} DATASET(S) EN SERIE")
    print(f"{'='*60}")
    print(f"Datasets encontrados:")
    for i, ds in enumerate(datasets, 1):
        print(f"  {i}. {ds}")
    print()
    
    # Procesar cada dataset en serie (uno tras otro)
    for i, dataset in enumerate(datasets, 1):
        print(f"\n[{i}/{len(datasets)}] Procesando dataset...")
        await procesar_dataset(dataset, limite=limite)
    
    print(f"\n{'='*60}")
    print(f"¡TODOS LOS DATASETS COMPLETADOS!")
    print(f"Total de datasets procesados: {len(datasets)}")
    print(f"{'='*60}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Procesa preguntas en paralelo usando múltiples modelos de IA de Ollama',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Procesar todos los datasets de la carpeta 'origen' en serie
  python procesar_preguntas2.py
  
  # Procesar solo las primeras 10 preguntas de cada dataset (test)
  python procesar_preguntas2.py --limit 10
  
  # Procesar un dataset específico
  python procesar_preguntas2.py --dataset origen/preguntas_spa.jsonl
  
  # Procesar todos los datasets de otra carpeta
  python procesar_preguntas2.py --carpeta otra_carpeta
  
  # Usar un servidor Ollama diferente
  OLLAMA_BASE_URL=http://otro-servidor:11434 python procesar_preguntas2.py
        """
    )
    
    parser.add_argument(
        '-c', '--carpeta',
        type=str,
        default='origen',
        help='Carpeta donde están los datasets (default: origen)'
    )
    
    parser.add_argument(
        '-d', '--dataset',
        type=str,
        default=None,
        help='Dataset específico a procesar (si no se especifica, procesa todos los de la carpeta)'
    )
    
    parser.add_argument(
        '-l', '--limit',
        type=int,
        default=None,
        help='Número máximo de preguntas a procesar por dataset (útil para hacer tests)'
    )
    
    args = parser.parse_args()
    
    asyncio.run(main(carpeta_origen=args.carpeta, limite=args.limit, dataset_especifico=args.dataset))

