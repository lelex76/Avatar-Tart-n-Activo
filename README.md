# Tartán Activo — Presentación información sonora en espacios contingentes

**Tartán Activo** es un avatar cuyo propósito es la transformación de Chile y la resistencia frente al ecocidio. Su identidad se sostiene en tres principios fundamentales: **justicia, ecología y equidad**. Su crítica es poética, firme y profundamente comprometida con la transformación de Chile.

---

## ¿Qué es este proyecto?

Este proyecto es una **presentación de información sonora en espacios contingentes**: una constelación viva hecha con audios que se conectan entre sí por su afinidad sonora.

Cada pieza es un nodo; cada puente, una relación posible. Al pinchar o deslizar sobre el grafo, el sonido salta, se cruza y se mezcla en el momento, armando una trama nueva e irrepetible. El espacio propone; quien recorre decide.

No es una producción cerrada ni una mezcla automática: es una intervención en vivo, una protesta computacional que busca reunir muchos más audios y hacer crecer un archivo sonoro de la resistencia territorial.

---

## Principios del Avatar

- **Justicia**: la crítica como herramienta de transformación social.
- **Ecología**: resistencia frente al ecocidio y defensa de los territorios.
- **Equidad**: horizontalidad en la construcción colectiva del archivo sonoro.

---

## Cómo funciona

- Se toman los audios y se agrupan según su cercanía sonora.
- El grafo muestra las relaciones: blanco para las más cercanas, rojo para las intermedias y azul para las más lejanas.
- Al hacer clic o deslizar sobre una conexión, el sonido cambia y se mezcla en tiempo real.
- El recorrido queda abierto: cada sesión arma una mezcla distinta.
- La interacción se puede grabar desde el navegador para compartirla en redes sociales.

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

5. Haz clic en los nodos para recorrer la constelación y, si quieres, graba la interacción con el botón `● GRABAR VIDEO`.

---

## Estructura del proyecto

```
kastremix/
├── audios/               # Colección de MP3
├── build_graph.py        # Genera el grafo interactivo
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
- Proponer nuevas formas de agrupar o relacionar los sonidos.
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