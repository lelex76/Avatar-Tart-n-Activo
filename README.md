# Tartán Activo — Presentación información sonora en espacios contingentes

**Tartán Activo** es un avatar cuyo propósito es la transformación de Chile y la resistencia frente al ecocidio. Su identidad se sostiene en tres principios fundamentales: **justicia, ecología y equidad**. Su crítica es poética, firme y profundamente comprometida con la transformación de Chile.

---

## ¿Qué es este proyecto?

Este proyecto es una **presentación de información sonora en espacios contingentes**: un sistema que convierte una colección de archivos MP3 en un grafo de constelaciones sonoras.

Cada nodo es una pieza; cada arista, un puente de similitud tímbrica (MFCC). Al hacer clic o deslizar sobre el grafo, el usuario **navega e improvisa** entre audios cercanos, generando una mezcla nueva e irrepetible en tiempo real. El sistema propone el espacio; la persona decide el recorrido.

Más que un remixer tradicional de producción musical, se trata de una **intervención en vivo** sobre la constelación: no se separan stems ni se recompone la armonía de forma automática. Es una protesta computacional que busca **reunir muchos más audios** y expandir el archivo sonoro de la resistencia territorial.

---

## Principios del Avatar

- **Justicia**: la crítica como herramienta de transformación social.
- **Ecología**: resistencia frente al ecocidio y defensa de los territorios.
- **Equidad**: horizontalidad en la construcción colectiva del archivo sonoro.

---

## Características técnicas

- Extracción automática de características tímbricas (MFCC) de cada MP3 con `librosa`.
- Construcción de un grafo de vecinos más cercanos (`scikit-learn` kNN).
- Visualización interactiva con `pyvis` / `vis.js`:
  - Fondo textil (arpillera).
  - Nodos circulares con imagen.
  - Aristas rectas finas clasificadas por cercanía:
    - **Blanco**: conexiones más cercanas.
    - **Rojo**: conexiones intermedias.
    - **Azul**: conexiones más lejanas.
- Reproducción inmediata al hacer clic en un nodo o seleccionar una arista.
- Marcador de protesta en pantalla: `TARTÁN ACTIVO · ECOCIDIO ES DELITO`.
- Grabación de la interacción directamente desde el navegador (video + audio) para redes sociales.
- Salida en `.webm` convertible a `.mp4` (H.264/AAC) para Instagram y Facebook.

---

## Requisitos

- Python 3.10+
- Librerías: `librosa`, `scikit-learn`, `pyvis`, `numpy`
- Opcional: `ffmpeg` para convertir `.webm` a `.mp4`

Instalación:

```bash
python3 -m pip install librosa scikit-learn pyvis numpy
```

---

## Uso rápido

1. Coloca tus archivos MP3 en la carpeta `audios/` (por ejemplo `01.mp3` a `18.mp3`).
2. Genera el grafo:

```bash
python3 build_graph.py
```

3. Levanta el servidor local:

```bash
python3 server.py
```

4. Abre en Chrome:

```
http://localhost:8765
```

5. Haz clic en los nodos para navegar la constelación y, si quieres, graba la interacción con el botón `● GRABAR VIDEO`.

---

## Estructura del proyecto

```
kastremix/
├── audios/               # Colección de MP3
├── build_graph.py        # Extrae MFCC y genera el grafo interactivo
├── server.py             # Servidor local para HTML, imagen y audio
├── graph.html            # Grafo generado (interactivo)
├── ok.png                # Fondo textil (arpillera)
├── manos.png             # Imagen de los nodos
└── README.md
```

---

## Cómo contribuir

Este proyecto está diseñado para **crecer en comunidad** y **reunir muchos más audios**. Puedes:

- Añadir nuevos audios a la carpeta `audios/` y regenerar el grafo.
- Proponer nuevos criterios de agrupación o métricas de similitud.
- Mejorar la interfaz, los visuales o la accesibilidad.
- Adaptar el proyecto a otras luchas territoriales o temáticas.

La idea es construir entre todas y todos un archivo sonoro de la resistencia.

---

## Convertir la grabación a MP4 para redes sociales

Si grabaste desde el navegador un archivo `.webm` y necesitas subirlo a Instagram o Facebook:

```bash
ffmpeg -i tartan_activo_remix.webm -c:v libx264 -c:a aac -b:a 192k -movflags +faststart tartan_activo_remix.mp4
```

Para versión vertical 9:16:

```bash
ffmpeg -i tartan_activo_remix.webm -c:v libx264 -c:a aac -b:a 192k -vf "crop=ih*9/16:ih" -movflags +faststart tartan_activo_remix_vertical.mp4
```

---

## Créditos

**Tartán Activo** — Avatar de transformación y crítica poética.  
Principios: Justicia, Ecología, Equidad.  
Compromiso: la transformación de Chile.