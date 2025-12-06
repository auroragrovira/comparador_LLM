# Comparador de Modelos LLM

Este proyecto es una suite de herramientas para evaluar, comparar y analizar las respuestas de diferentes Grandes Modelos de Lenguaje (LLMs) como GPT-4, DeepSeek, Google Gemini y modelos open-source vía Ollama.

## 🚀 Funcionalidades

### 1. Procesamiento Masivo de Preguntas
- **`procesar_preguntas.py`**: Script asíncrono que envía preguntas un archivo JSONL a múltiples APIs comerciales en paralelo.
- **`procesar_preguntas_ollama.py`**: Versión adaptada para trabajar con modelos locales o autohospedados usando **Ollama** (ej. Llama 3, Mistral, Gemma).

### 2. Análisis de Calidad y Unicidad
- **`analizar_similitud_preguntas.py`**: Herramienta analítica que utiliza embeddings (representaciones vectoriales del texto) para comparar semánticamente las respuestas de los diferentes modelos.
  - Detecta qué modelo ofrece la respuesta más "única" o divergente del resto.
  - Calcula matrices de similitud de coseno.

## 📂 Organización

- **`origen/`**: Carpeta donde deben colocarse los datasets de preguntas (formato `.jsonl`).
- **`respuestas_api/`** y **`respuestas/`**: Carpetas donde se guardan automáticamente las respuestas generadas.

## 🛠️ Tecnologías

- **Python Asíncrono (`asyncio`, `aiohttp`)**: Para maximizar la velocidad de procesamiento al realizar cientos de peticiones simultáneas.
- **Sentence Transformers**: Para el cálculo de embeddings y similitud semántica.
- **Soporte Multi-Proveedor**: Arquitectura flexible diseñada para conectar con OpenAI, Google AI, DeepSeek y Ollama.
