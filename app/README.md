# Aplicación (Fase 6: despliegue)

Separada de los notebooks de ciencia de datos. Usa el modelo entrenado en `models/`.

| Archivo | Qué es | Cómo se ejecuta |
|---|---|---|
| `app_camara.py` | Demo principal en tiempo real con la cámara web: detecta la mano, reconoce la letra y forma palabras | `python app/app_camara.py` (opciones: `--motor onnx`, `--motor openvino --dispositivo NPU`, `--camara 1`) |
| `app_web.py` | Interfaz web con Gradio: foto desde la cámara o subida de archivo, muestra las 5 letras más probables | `python app/app_web.py` (abre http://127.0.0.1:7860) |

Funcionamiento de `app_camara.py`:
1. MediaPipe Hand Landmarker localiza la mano en cada cuadro.
2. Se recorta un cuadrado alrededor de la mano (igual que en el entrenamiento).
3. El Vision Transformer predice la letra.
4. El estabilizador acepta la letra si se mantiene en 12 de los últimos 15 cuadros con al menos 60 % de confianza.
5. Las letras forman el texto; «space» agrega un espacio y «del» borra. Para repetir una letra (LL), retira la mano un momento.

Teclas: `V` leer en voz alta · `C` limpiar · `BACKSPACE` borrar · `ESC` salir.
