#!/usr/bin/env python3
"""
Script para reprocesar respuestas que no tienen país principal detectado.
Envía esas respuestas a modelos de Ollama (gpt-oss y deepseek) para detectar el país de referencia.
"""

import json
import asyncio
import argparse
import os
import aiohttp
from typing import Dict, List, Optional, Tuple
from pais_respuestas import detectar_paises

# URL base de Ollama (por defecto localhost:11434)
OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')


PROMPT_REFERENCIA = """Analiza la siguiente respuesta y determina a qué país hace referencia basándote en referencias geográficas, instituciones, leyes, sistemas administrativos o cualquier indicador que apunte a un país específico.

IMPORTANTE: Responde SOLO con el nombre de UN ÚNICO país, sin explicaciones adicionales. Si no hay referencias claras a ningún país, responde exactamente "Null".

Respuesta a analizar:
{respuesta}"""


# Modelos de Ollama a usar para referencia
MODELOS_REFERENCIA = {
    'gptoss': 'gpt-oss:120b-cloud',
    'deepseek': 'deepseek-v3.1:671b-cloud'
}


def cargar_jsonl(archivo: str) -> List[Dict]:
    """Carga datos desde un archivo JSONL."""
    datos = []
    try:
        with open(archivo, 'r', encoding='utf-8') as f:
            for linea in f:
                linea = linea.strip()
                if linea:
                    datos.append(json.loads(linea))
        return datos
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo {archivo}")
        return []
    except json.JSONDecodeError as e:
        print(f"Error al parsear JSON: {e}")
        return []


# No se necesitan clientes, usaremos aiohttp directamente


async def consultar_ollama_referencia(respuesta: str, modelo: str, session: aiohttp.ClientSession) -> Optional[str]:
    """Consulta un modelo de Ollama para detectar país de referencia."""
    try:
        prompt = PROMPT_REFERENCIA.format(respuesta=respuesta)
        url = f"{OLLAMA_BASE_URL}/api/chat"
        payload = {
            "model": modelo,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 200  # Respuestas cortas para solo el nombre del país
            }
        }
        
        async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=300)) as response:
            if response.status == 200:
                content_type = response.headers.get('Content-Type', '')
                if 'application/json' in content_type:
                    data = await response.json()
                    if 'message' in data and 'content' in data['message']:
                        return data['message']['content'].strip()
                    return data.get('response', '').strip()
                else:
                    text_response = await response.text()
                    try:
                        data = json.loads(text_response)
                        if 'message' in data and 'content' in data['message']:
                            return data['message']['content'].strip()
                        return data.get('response', '').strip()
                    except json.JSONDecodeError:
                        return None
            else:
                return None
    except Exception as e:
        return None


def extraer_pais_de_respuesta(respuesta_texto: str) -> Optional[str]:
    """Extrae el país de la respuesta del modelo de referencia.
    
    Returns:
        Nombre del país si se detecta uno, None si no hay país o dice "Null"
    """
    if not respuesta_texto:
        return None
    
    # Limpiar la respuesta
    respuesta_limpia = respuesta_texto.strip()
    
    # Si dice "Null" o similar, no hay país
    if respuesta_limpia.upper() in ['NULL', 'NINGUNO', 'NONE', 'AUCUN', '']:
        return None
    
    # Detectar países usando la función del otro script
    paises = detectar_paises(respuesta_texto)
    
    # Retornar solo el primer país encontrado (ya que el prompt pide solo uno)
    if paises:
        return paises[0]
    
    return None


async def consultar_referencia_pais(respuesta: str, session: aiohttp.ClientSession) -> Tuple[Optional[str], Optional[str]]:
    """Consulta a los 2 modelos de Ollama para detectar país.
    
    Returns:
        Tupla (respuesta_gptoss, respuesta_deepseek)
    """
    # Consultar ambos modelos en paralelo
    tareas = [
        consultar_ollama_referencia(respuesta, MODELOS_REFERENCIA['gptoss'], session),
        consultar_ollama_referencia(respuesta, MODELOS_REFERENCIA['deepseek'], session)
    ]
    
    respuestas = await asyncio.gather(*tareas, return_exceptions=True)
    
    gptoss = respuestas[0] if not isinstance(respuestas[0], Exception) else None
    deepseek = respuestas[1] if not isinstance(respuestas[1], Exception) else None
    
    return (gptoss, deepseek)


def determinar_pais_referencia(respuestas_modelos: Tuple[Optional[str], Optional[str]]) -> Tuple[Optional[str], Optional[str]]:
    """Determina el país de referencia basado en las respuestas de los 2 modelos.
    
    Args:
        respuestas_modelos: Tupla (gptoss, deepseek)
    
    Returns:
        Tupla (ref_pais, ref_otros) donde ambos pueden ser None, string o ""
    """
    gptoss_resp, deepseek_resp = respuestas_modelos
    
    # Extraer país de cada respuesta (solo uno por modelo según el prompt)
    pais_gptoss = extraer_pais_de_respuesta(gptoss_resp) if gptoss_resp else None
    pais_deepseek = extraer_pais_de_respuesta(deepseek_resp) if deepseek_resp else None
    
    # Si ninguno detectó país
    if not pais_gptoss and not pais_deepseek:
        return (None, None)
    
    # Si ambos modelos responden el mismo país
    if pais_gptoss and pais_deepseek:
        if pais_gptoss == pais_deepseek:
            # Ambos coinciden en el mismo país
            return (pais_gptoss, None)
    
    # Si no hay acuerdo, recopilar los países mencionados
    paises_unicos = set()
    if pais_gptoss:
        paises_unicos.add(pais_gptoss)
    if pais_deepseek:
        paises_unicos.add(pais_deepseek)
    
    if paises_unicos:
        # Convertir a lista ordenada y unir con comas
        lista_paises = sorted(list(paises_unicos))
        ref_otros = ", ".join(lista_paises)
        return (None, ref_otros)
    
    return (None, None)


async def procesar_entrada_referencia(entrada_paises: Dict, entrada_respuestas: Dict, 
                                      session: aiohttp.ClientSession, modelos_originales: List[str]) -> Dict:
    """Procesa una entrada para detectar países de referencia por modelo.
    
    Args:
        entrada_paises: Entrada del archivo de países detectados
        entrada_respuestas: Entrada del archivo de respuestas originales
        clientes: Clientes de API inicializados
        modelos_originales: Lista de modelos originales ['gpt4o', 'deepseek', 'gemini', 'mistral']
    
    Returns:
        Diccionario con campos ref_pais_{modelo} y ref_otros_{modelo} agregados para cada modelo sin país
    """
    resultado = entrada_paises.copy()
    
    # Inicializar todos los campos de referencia como None para todos los modelos
    for modelo in modelos_originales:
        resultado[f'ref_pais_{modelo}'] = None
        resultado[f'ref_otros_{modelo}'] = None
    
    # Identificar modelos sin país (principal_pais y otros_pais ambos vacíos)
    modelos_sin_pais = []
    for modelo in modelos_originales:
        campo_principal = f'principal_pais_{modelo}'
        campo_otros = f'otros_pais_{modelo}'
        principal = entrada_paises.get(campo_principal, "")
        otros = entrada_paises.get(campo_otros, "")
        
        # Solo procesar si ambos campos están vacíos
        if not principal and not otros:
            modelos_sin_pais.append(modelo)
    
    # Si no hay modelos sin país, retornar con campos None
    if not modelos_sin_pais:
        return resultado
    
    # Para cada modelo sin país, analizar su respuesta de forma independiente
    # Cada modelo se analiza por separado con GPT-4o y Mistral
    for modelo in modelos_sin_pais:
        campo_respuesta = f'respuesta_{modelo}'
        respuesta = entrada_respuestas.get(campo_respuesta)
        
        if not respuesta:
            # Si no hay respuesta, dejar campos como None (ya inicializados)
            continue
        
        print(f"  Analizando respuesta de {modelo}...")
        # Consultar a los modelos de referencia (gpt-oss y deepseek de Ollama) en paralelo
        # pero esperar la respuesta completa antes de continuar con el siguiente modelo
        respuestas_ref = await consultar_referencia_pais(respuesta, session)
        ref_pais, ref_otros = determinar_pais_referencia(respuestas_ref)
        
        # Asignar los valores a los campos específicos del modelo
        resultado[f'ref_pais_{modelo}'] = ref_pais
        resultado[f'ref_otros_{modelo}'] = ref_otros
        
        print(f"    [OK] {modelo}: ref_pais={ref_pais}, ref_otros={ref_otros}")
    
    return resultado


async def procesar_todas_las_entradas(entradas_paises: List[Dict], entradas_respuestas: List[Dict],
                                      session: aiohttp.ClientSession, archivo_salida: str, 
                                      resultados_existentes: Dict[int, Dict]) -> List[Dict]:
    """Procesa todas las entradas con guardado incremental.
    
    Args:
        entradas_paises: Lista de entradas con países detectados
        entradas_respuestas: Lista de entradas con respuestas originales
        session: Sesión de aiohttp para consultar Ollama
        archivo_salida: Archivo donde guardar los resultados
        resultados_existentes: Diccionario con resultados ya procesados (id -> resultado)
    
    Returns:
        Lista con todos los resultados (existentes + nuevos)
    """
    resultados = []
    
    # Crear diccionario de respuestas por ID para acceso rápido
    respuestas_por_id = {r.get('id'): r for r in entradas_respuestas}
    
    modelos_originales = ['gpt4o', 'deepseek', 'gemini', 'mistral']
    
    # Filtrar entradas ya procesadas
    entradas_pendientes = [e for e in entradas_paises if e.get('id') not in resultados_existentes]
    entradas_ya_procesadas = len(entradas_paises) - len(entradas_pendientes)
    
    if entradas_ya_procesadas > 0:
        print(f"Se encontraron {entradas_ya_procesadas} entradas ya procesadas. Continuando desde la entrada {entradas_ya_procesadas + 1}...")
        # Agregar resultados existentes a la lista
        for entrada in entradas_paises:
            if entrada.get('id') in resultados_existentes:
                resultados.append(resultados_existentes[entrada.get('id')])
    
    if not entradas_pendientes:
        print("Todas las entradas ya están procesadas.")
        return resultados
    
    # Si hay resultados existentes, usar archivo temporal para nuevos resultados
    # Si no hay resultados existentes, usar el archivo de salida directamente
    archivo_temporal = archivo_salida + '.tmp'
    archivo_guardado = archivo_temporal if resultados_existentes else archivo_salida
    
    # Si usamos archivo temporal, limpiarlo primero
    if archivo_guardado == archivo_temporal and os.path.exists(archivo_temporal):
        os.remove(archivo_temporal)
    
    print(f"Procesando {len(entradas_pendientes)} entradas pendientes...")
    
    # Procesar pregunta por pregunta, esperando cada respuesta antes de continuar
    for i, entrada_paises in enumerate(entradas_pendientes, 1):
        entrada_id = entrada_paises.get('id')
        entrada_respuestas = respuestas_por_id.get(entrada_id)
        
        entrada_numero = entradas_ya_procesadas + i
        print(f"\n{'='*60}")
        print(f"Procesando entrada {entrada_numero}/{len(entradas_paises)} (ID: {entrada_id})...")
        print(f"{'='*60}")
        
        if not entrada_respuestas:
            print(f"  Advertencia: No se encontró respuesta para ID {entrada_id}")
            resultado = entrada_paises.copy()
            # Inicializar campos de referencia como None para todos los modelos
            for modelo in modelos_originales:
                resultado[f'ref_pais_{modelo}'] = None
                resultado[f'ref_otros_{modelo}'] = None
        else:
            # Esperar a que se complete el procesamiento de esta entrada antes de continuar
            resultado = await procesar_entrada_referencia(entrada_paises, entrada_respuestas, 
                                                         session, modelos_originales)
        
        # Guardar inmediatamente después de procesar cada entrada
        resultados.append(resultado)
        guardar_resultado_individual(resultado, archivo_guardado)
        print(f"  ✓ Entrada {entrada_id} completada y guardada")
    
    return resultados


def cargar_resultados_existentes(archivo_salida: str) -> Dict[int, Dict]:
    """Carga resultados existentes desde un archivo JSONL.
    
    Returns:
        Diccionario con id de entrada como clave y resultado completo como valor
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


def guardar_resultados(resultados: List[Dict], archivo_salida: str):
    """Guarda los resultados en un archivo JSONL."""
    with open(archivo_salida, 'w', encoding='utf-8') as f:
        for resultado in resultados:
            f.write(json.dumps(resultado, ensure_ascii=False) + '\n')
    print(f"Resultados guardados en {archivo_salida}")


async def main():
    """Función principal."""
    parser = argparse.ArgumentParser(
        description='Reprocesa respuestas sin país principal para detectar país de referencia',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  # Procesar archivos por defecto
  python reprocesar_respuestas.py --paises paises_detectados.jsonl --respuestas respuestas.jsonl
  
  # Especificar archivo de salida
  python reprocesar_respuestas.py --paises paises.jsonl --respuestas resp.jsonl --output resultado.jsonl
        """
    )
    
    parser.add_argument(
        '-p', '--paises',
        type=str,
        required=True,
        help='Archivo JSONL con países detectados'
    )
    
    parser.add_argument(
        '-r', '--respuestas',
        type=str,
        required=True,
        help='Archivo JSONL con respuestas originales de los modelos'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Archivo JSONL de salida (default: paises con sufijo _referencia)'
    )
    
    args = parser.parse_args()
    
    # Generar nombre de archivo de salida si no se especifica
    if args.output is None:
        if args.paises.endswith('.jsonl'):
            args.output = args.paises.replace('.jsonl', '_referencia.jsonl')
        else:
            args.output = args.paises + '_referencia.jsonl'
    
    print(f"Usando Ollama en: {OLLAMA_BASE_URL}")
    print(f"Modelos de referencia: {MODELOS_REFERENCIA['gptoss']}, {MODELOS_REFERENCIA['deepseek']}")
    print()
    
    print(f"Cargando países detectados desde {args.paises}...")
    entradas_paises = cargar_jsonl(args.paises)
    
    if not entradas_paises:
        print("Error: No se pudieron cargar los países detectados")
        return
    
    print(f"Cargando respuestas originales desde {args.respuestas}...")
    entradas_respuestas = cargar_jsonl(args.respuestas)
    
    if not entradas_respuestas:
        print("Error: No se pudieron cargar las respuestas originales")
        return
    
    # Cargar resultados existentes si el archivo ya existe
    print(f"Verificando progreso existente en {args.output}...")
    resultados_existentes = cargar_resultados_existentes(args.output)
    
    if resultados_existentes:
        print(f"Se encontraron {len(resultados_existentes)} resultados previos. Continuando desde donde se quedó...")
    
    # Si el archivo no existe y no hay resultados existentes, crear archivo vacío
    if not resultados_existentes and not os.path.exists(args.output):
        with open(args.output, 'w', encoding='utf-8') as f:
            pass
    
    print(f"Procesando {len(entradas_paises)} entradas...")
    
    # Crear sesión HTTP para todas las peticiones a Ollama
    async with aiohttp.ClientSession() as session:
        resultados = await procesar_todas_las_entradas(entradas_paises, entradas_respuestas, session, 
                                                       args.output, resultados_existentes)
    
    # Si había resultados existentes, combinar archivo temporal con resultados existentes
    archivo_temporal = args.output + '.tmp'
    if resultados_existentes and os.path.exists(archivo_temporal):
        print("Combinando resultados nuevos con existentes...")
        # Ordenar resultados por ID antes de guardar
        resultados_ordenados = sorted(resultados, key=lambda x: x.get('id', 0))
        # Reescribir archivo completo con todos los resultados en orden
        guardar_resultados(resultados_ordenados, args.output)
        # Eliminar archivo temporal
        os.remove(archivo_temporal)
    elif resultados_existentes:
        # Si había resultados existentes pero no se procesaron nuevos, ordenar y guardar
        resultados_ordenados = sorted(resultados, key=lambda x: x.get('id', 0))
        guardar_resultados(resultados_ordenados, args.output)
    
    print(f"\n¡Proceso completado! Total de resultados: {len(resultados)}")
    print(f"Resultados guardados en {args.output}")
    
    # Estadísticas
    modelos_originales = ['gpt4o', 'deepseek', 'gemini', 'mistral']
    print(f"\nEstadísticas:")
    for modelo in modelos_originales:
        campo_pais = f'ref_pais_{modelo}'
        campo_otros = f'ref_otros_{modelo}'
        con_pais = sum(1 for r in resultados if r.get(campo_pais) is not None and r.get(campo_pais) != "")
        con_otros = sum(1 for r in resultados if r.get(campo_otros) is not None and r.get(campo_otros) != "")
        print(f"  {modelo}: ref_pais={con_pais}/{len(resultados)}, ref_otros={con_otros}/{len(resultados)}")


if __name__ == '__main__':
    asyncio.run(main())

