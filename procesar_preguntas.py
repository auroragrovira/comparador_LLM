#!/usr/bin/env python3
"""
Script para procesar preguntas en paralelo usando múltiples modelos de IA.
Envía cada pregunta a todos los modelos y agrega las respuestas al JSON.

Modelos soportados:
- GPT-4o (OpenAI)
- DeepSeek Chat
- Gemini Pro

Nota: Si algún modelo no responde, verifica el nombre del modelo en la
documentación oficial de cada API y ajusta el código en las funciones
de consulta correspondientes.
"""

import json
import asyncio
import argparse
import aiohttp
import os
import glob
from typing import Dict, List, Optional
import openai
from openai import AsyncOpenAI


# Configuración de modelos
MODELOS = {
    'gpt4o': {
        'nombre': 'gpt-4o',
        'tipo': 'openai',
        'clave': 'chatGPT'
    },
    'deepseek': {
        'nombre': 'deepseek-chat',
        'tipo': 'openai_compatible',
        'clave': 'deepseek',
        'base_url': 'https://api.deepseek.com/v1'
    },
    'gemini': {
        'nombre': 'gemini-2.5-flash-lite',
        'tipo': 'gemini',
        'clave': 'gemini'
    }
}


def cargar_claves_api(archivo: str = 'api_keys') -> Dict[str, str]:
    """Carga las claves API desde el archivo."""
    claves = {}
    try:
        with open(archivo, 'r', encoding='utf-8') as f:
            for linea in f:
                linea = linea.strip()
                if '=' in linea:
                    nombre, clave = linea.split('=', 1)
                    claves[nombre] = clave
        return claves
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {archivo}")
        return {}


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


async def consultar_gpt4o(pregunta: str, cliente: AsyncOpenAI) -> Optional[str]:
    """Consulta GPT-4o usando OpenAI API."""
    try:
        respuesta = await cliente.chat.completions.create(
            model='gpt-4o',
            messages=[
                {'role': 'user', 'content': pregunta}
            ],
            temperature=0.7,
            max_tokens=1000
        )
        return respuesta.choices[0].message.content
    except Exception as e:
        print(f"Error en GPT-4o: {e}")
        return None


async def consultar_deepseek(pregunta: str, cliente: AsyncOpenAI) -> Optional[str]:
    """Consulta DeepSeek Chat usando API compatible con OpenAI."""
    try:
        respuesta = await cliente.chat.completions.create(
            model='deepseek-chat',
            messages=[
                {'role': 'user', 'content': pregunta}
            ],
            temperature=0.7,
            max_tokens=1000
        )
        return respuesta.choices[0].message.content
    except Exception as e:
        print(f"Error en DeepSeek: {e}")
        return None


async def consultar_gemini(pregunta: str, api_key: str, session: aiohttp.ClientSession) -> Optional[str]:
    """Consulta Gemini usando la API REST de Google."""
    try:
        # Usar gemini-2.5-flash-lite con v1beta
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-lite:generateContent?key={api_key}"
        payload = {
            "contents": [{
                "parts": [{
                    "text": pregunta
                }]
            }]
        }
        
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as response:
            if response.status == 200:
                data = await response.json()
                if 'candidates' in data and len(data['candidates']) > 0:
                    if 'content' in data['candidates'][0] and 'parts' in data['candidates'][0]['content']:
                        if len(data['candidates'][0]['content']['parts']) > 0:
                            return data['candidates'][0]['content']['parts'][0].get('text', '').strip()
                return None
            else:
                error_text = await response.text()
                print(f"Error en Gemini: HTTP {response.status} - {error_text[:200]}")
                return None
    except asyncio.TimeoutError:
        print(f"Error en Gemini: Timeout esperando respuesta")
        return None
    except Exception as e:
        print(f"Error en Gemini: {e}")
        return None


def inicializar_clientes(claves: Dict[str, str]) -> Dict:
    """Inicializa todos los clientes de API una sola vez."""
    clientes = {}
    
    # OpenAI (GPT-4o)
    if claves.get('chatGPT'):
        clientes['gpt4o_client'] = AsyncOpenAI(api_key=claves.get('chatGPT'))
    
    # DeepSeek
    if claves.get('deepseek'):
        clientes['deepseek_client'] = AsyncOpenAI(
            api_key=claves.get('deepseek'),
            base_url='https://api.deepseek.com/v1'
        )
    
    # Gemini - guardamos la API key para usar en la función async
    if claves.get('gemini'):
        clientes['gemini_api_key'] = claves.get('gemini')
    
    return clientes


async def procesar_pregunta(pregunta_data: Dict, clientes: Dict, session: aiohttp.ClientSession) -> Dict:
    """Procesa una pregunta enviándola a todos los modelos en paralelo."""
    pregunta = pregunta_data['question']
    resultado = pregunta_data.copy()
    
    # Ejecutar todas las consultas en paralelo
    async def consulta_nula():
        return None
    
    # Crear todas las tareas para ejecutarlas en paralelo
    tareas = []
    
    # GPT-4o (asíncrono)
    if 'gpt4o_client' in clientes:
        tareas.append(consultar_gpt4o(pregunta, clientes['gpt4o_client']))
    else:
        tareas.append(consulta_nula())
    
    # DeepSeek (asíncrono)
    if 'deepseek_client' in clientes:
        tareas.append(consultar_deepseek(pregunta, clientes['deepseek_client']))
    else:
        tareas.append(consulta_nula())
    
    # Gemini (asíncrono con aiohttp)
    if 'gemini_api_key' in clientes:
        tareas.append(consultar_gemini(pregunta, clientes['gemini_api_key'], session))
    else:
        tareas.append(consulta_nula())
    
    # Ejecutar todas las tareas en paralelo
    respuestas = await asyncio.gather(*tareas, return_exceptions=True)
    
    # Agregar respuestas al resultado
    resultado['respuesta_gpt4o'] = respuestas[0] if not isinstance(respuestas[0], Exception) else None
    resultado['respuesta_deepseek'] = respuestas[1] if not isinstance(respuestas[1], Exception) else None
    resultado['respuesta_gemini'] = respuestas[2] if not isinstance(respuestas[2], Exception) else None
    
    return resultado


async def procesar_todas_las_preguntas(preguntas: List[Dict], claves: Dict[str, str], 
                                       archivo_salida: str, resultados_existentes: Dict[int, Dict]) -> List[Dict]:
    """Procesa todas las preguntas con guardado incremental.
    
    Args:
        preguntas: Lista de preguntas a procesar
        claves: Diccionario con claves API
        archivo_salida: Archivo donde guardar los resultados
        resultados_existentes: Diccionario con resultados ya procesados (id -> resultado)
    
    Returns:
        Lista con todos los resultados (existentes + nuevos)
    """
    resultados = []
    clientes = inicializar_clientes(claves)  # Inicializar clientes una vez
    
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
    
    # Procesar en lotes para evitar sobrecarga
    batch_size = 5
    archivo_temporal = archivo_salida + '.tmp'
    
    # Si hay resultados existentes, usar archivo temporal para nuevos resultados
    # Si no hay resultados existentes, usar el archivo de salida directamente
    archivo_guardado = archivo_temporal if resultados_existentes else archivo_salida
    
    # Si usamos archivo temporal, limpiarlo primero
    if archivo_guardado == archivo_temporal and os.path.exists(archivo_temporal):
        os.remove(archivo_temporal)
    
    # Crear sesión aiohttp para Gemini
    async with aiohttp.ClientSession() as session:
        for i in range(0, len(preguntas_pendientes), batch_size):
            batch = preguntas_pendientes[i:i + batch_size]
            pregunta_inicio = preguntas_ya_procesadas + i + 1
            pregunta_fin = preguntas_ya_procesadas + min(i + batch_size, len(preguntas_pendientes))
            print(f"Procesando preguntas {pregunta_inicio} a {pregunta_fin} de {len(preguntas)}...")
            
            tareas = [procesar_pregunta(p, clientes, session) for p in batch]
            batch_resultados = await asyncio.gather(*tareas, return_exceptions=True)
            
            # Guardar cada resultado inmediatamente
            for res in batch_resultados:
                if isinstance(res, Exception):
                    print(f"Error procesando pregunta: {res}")
                else:
                    resultados.append(res)
                    # Guardar inmediatamente para no perder progreso
                    guardar_resultado_individual(res, archivo_guardado)
                    print(f"  ✓ Pregunta {res.get('id', '?')} guardada")
    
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


def verificar_archivo_completo(archivo_preguntas: str, archivo_respuestas: str) -> bool:
    """Verifica si el archivo de respuestas existe y está completo.
    
    Args:
        archivo_preguntas: Ruta al archivo de preguntas
        archivo_respuestas: Ruta al archivo de respuestas
    
    Returns:
        True si el archivo existe y tiene el mismo número de líneas que las preguntas
    """
    if not os.path.exists(archivo_respuestas):
        return False
    
    # Contar preguntas
    num_preguntas = 0
    try:
        with open(archivo_preguntas, 'r', encoding='utf-8') as f:
            for _ in f:
                num_preguntas += 1
    except Exception:
        return False
    
    # Contar respuestas
    num_respuestas = 0
    try:
        with open(archivo_respuestas, 'r', encoding='utf-8') as f:
            for linea in f:
                linea = linea.strip()
                if linea:
                    num_respuestas += 1
    except Exception:
        return False
    
    return num_respuestas >= num_preguntas


async def procesar_dataset(dataset: str, claves: Dict[str, str], limite: Optional[int] = None, 
                          salida: Optional[str] = None):
    """Procesa un dataset individual.
    
    Args:
        dataset: Ruta al archivo JSONL con las preguntas
        claves: Diccionario con claves API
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
        # Crear carpeta respuestas_api si no existe
        carpeta_respuestas = 'respuestas_api'
        if not os.path.exists(carpeta_respuestas):
            os.makedirs(carpeta_respuestas)
        
        # Extraer nombre del archivo sin la ruta
        nombre_archivo = os.path.basename(dataset)
        # Cambiar "preguntas" por "respuestas"
        nombre_base = nombre_archivo.replace('.jsonl', '').replace('preguntas_', 'respuestas_')
        if limite:
            salida = os.path.join(carpeta_respuestas, f'{nombre_base}_limit{limite}.jsonl')
        else:
            salida = os.path.join(carpeta_respuestas, f'{nombre_base}.jsonl')
    
    # Verificar si el archivo ya está completo
    if verificar_archivo_completo(dataset, salida):
        print(f"✓ Archivo {salida} ya existe y está completo. Saltando...")
        return
    
    # Cargar resultados existentes si el archivo ya existe
    print(f"Verificando progreso existente en {salida}...")
    resultados_existentes = cargar_resultados_existentes(salida)
    
    if resultados_existentes:
        print(f"Se encontraron {len(resultados_existentes)} resultados previos. Continuando desde donde se quedó...")
    
    if limite:
        print(f"Procesando {len(preguntas)} preguntas (limitado a {limite}) con {len(MODELOS)} modelos...")
    else:
        print(f"Procesando {len(preguntas)} preguntas con {len(MODELOS)} modelos...")
    
    # Procesar preguntas (guardará incrementalmente)
    resultados = await procesar_todas_las_preguntas(preguntas, claves, salida, resultados_existentes)
    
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
    print("Cargando claves API...")
    claves = cargar_claves_api()
    
    if not claves:
        print("Error: No se pudieron cargar las claves API")
        return
    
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
        await procesar_dataset(dataset, claves, limite=limite)
    
    print(f"\n{'='*60}")
    print(f"¡TODOS LOS DATASETS COMPLETADOS!")
    print(f"Total de datasets procesados: {len(datasets)}")
    print(f"{'='*60}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Procesa preguntas en paralelo usando múltiples modelos de IA',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Procesar todos los datasets de la carpeta 'origen' en serie
  python procesar_preguntas.py
  
  # Procesar solo las primeras 10 preguntas de cada dataset (test)
  python procesar_preguntas.py --limit 10
  
  # Procesar un dataset específico
  python procesar_preguntas.py --dataset origen/preguntas_spa.jsonl
  
  # Procesar todos los datasets de otra carpeta
  python procesar_preguntas.py --carpeta otra_carpeta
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

