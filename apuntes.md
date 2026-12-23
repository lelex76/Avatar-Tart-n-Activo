# Tartán Activo — Apuntes de la Versión 2

La V2 no reemplaza a la primera: la acompaña y la hace crecer.

## Qué se agregó

- **Más audios**: el sistema detecta automáticamente todos los MP3 de la carpeta `audios/` (hoy son 29, y pueden ser muchos más).
- **Constelaciones**: los sonidos se agrupan solos por afinidad, y cada grupo tiene su color.
- **Búsqueda y filtro**: puedes buscar una pieza por nombre o mirar solo una constelación.
- **Mezcla viva**: hasta tres audios pueden sonar a la vez, cruzándose suavemente en lugar de cortarse de golpe.
- **Criatura abstracta tipo pulpo**: cada nodo que recorres hace brotar un tentáculo desde el centro hacia ese nodo. Mientras más audios tocas, más crece la criatura. Abajo a la derecha se lee su porcentaje de complejidad.
- **Consigna en pantalla**: *Ecología, Equidad y Justicia para el Pueblo de Chile*.
- **Modo presentación**: con la tecla `P` se ocultan los controles para grabar limpio.
- **Grabación integrada**: botón para grabar la interacción con audio y bajar un `.webm` listo para convertir a MP4.
- **Caché**: la primera vez analiza los audios; después recuerda lo aprendido y arranca al instante.

## Cómo se usa

1. Generar el grafo:

   python3 build_graph_v2.py

2. Levantar el servidor:

   python3 server_v2.py

3. Abrir en Chrome:

   http://localhost:8766

## Idea de fondo

La V1 mostraba las relaciones entre los audios.  
La V2 convierte ese recorrido en un cuerpo que se arma al escucharlo: una criatura de complejidad creciente hecha de voces, territorios y memoria sonora.

**Tartán Activo** — Justicia, Ecología y Equidad para la transformación de Chile.