import sys
import os

from App import logic as lc
from Entrenamiento import toma_de_fotos as tmd

def print_menu():
    print("\n" + "="*50)
    print("   SISTEMA DE RECONOCIMIENTO FACIAL")
    print("="*50)
    print("  1 - Capturar fotos de entrenamiento")
    print("  2 - Entrenar modelo")
    print("  3 - Iniciar reconocimiento facial")
    print("  4 - Salir")
    print("="*50)

def verificar_dependencias():
    """Verifica que las carpetas y archivos necesarios existan"""
    base_dir = os.path.dirname(__file__)
    entrenamiento_dir = os.path.abspath(os.path.join(base_dir, "Entrenamiento"))
    haarcascades_dir  = os.path.join(entrenamiento_dir, "data", "haarcascades")
    data_photos_dir   = os.path.join(entrenamiento_dir, "data_photos")
    modelo_path       = os.path.join(entrenamiento_dir, "Entrenamiento_LBPH.xml")

    print("\n  Verificando estructura del proyecto...")
    errores = []

    if not os.path.exists(haarcascades_dir):
        errores.append("  [!] No se encontró la carpeta de clasificadores: " + haarcascades_dir)
    if not os.path.exists(data_photos_dir):
        errores.append("  [!] No se encontró la carpeta data_photos (ejecute opción 1 primero)")

    if errores:
        for e in errores:
            print(e)
            
#================================================================
    else:
        fotos = sum(
            len(os.listdir(os.path.join(data_photos_dir, p)))
            for p in os.listdir(data_photos_dir)
            if os.path.isdir(os.path.join(data_photos_dir, p))
        ) if os.path.exists(data_photos_dir) else 0

        personas = len(os.listdir(data_photos_dir)) if os.path.exists(data_photos_dir) else 0
        modelo_ok = os.path.exists(modelo_path)

        print("  [✓] Clasificadores encontrados")
        print("  [{}] Fotos de entrenamiento: {} fotos / {} persona(s)".format(
            "✓" if fotos > 0 else "!", fotos, personas))
        print("  [{}] Modelo entrenado: {}".format(
            "✓" if modelo_ok else "!", "Listo" if modelo_ok else "No encontrado (ejecute opción 2)"))

def ejecutar_captura():
    print("\n" + "-"*50)
    print("  PASO 1 — Captura de fotos de entrenamiento")
    print("-"*50)
    print("  Se abrirá la cámara y se guiarán las poses.")
    print("  Controles durante la captura:")
    print("    ESPACIO → iniciar cada sesión de pose")
    print("    Q       → saltar sesión actual")
    confirmar = input("\n  ¿Desea continuar? (s/n): ").strip().lower()
    if confirmar != "s":
        print("  Captura cancelada.")
        return

def ejecutar_entrenamiento():
    print("\n" + "-"*50)
    print("  PASO 2 — Entrenamiento del modelo")
    print("-"*50)

    base_dir         = os.path.dirname(__file__)
    entrenamiento_dir = os.path.abspath(os.path.join(base_dir, "Entrenamiento"))
    data_photos_dir  = os.path.join(entrenamiento_dir, "data_photos")

    if not os.path.exists(data_photos_dir) or len(os.listdir(data_photos_dir)) == 0:
        print("  [!] No hay fotos de entrenamiento.")
        print("  Por favor ejecute primero la opción 1.")
        return

    personas = os.listdir(data_photos_dir)
    print("  Personas encontradas para entrenar:")
    for p in personas:
        ruta_p = os.path.join(data_photos_dir, p)
        if os.path.isdir(ruta_p):
            n_fotos = len(os.listdir(ruta_p))
            print("    - {} ({} fotos)".format(p, n_fotos))

    confirmar = input("\n  ¿Iniciar entrenamiento? (s/n): ").strip().lower()
    if confirmar != "s":
        print("  Entrenamiento cancelado.")
        return

    from Entrenamiento import training

def ejecutar_reconocimiento():
    print("\n" + "-"*50)
    print("  PASO 3 — Reconocimiento facial en tiempo real")
    print("-"*50)

    base_dir          = os.path.dirname(__file__)
    entrenamiento_dir = os.path.abspath(os.path.join(base_dir, "Entrenamiento"))
    modelo_path       = os.path.join(entrenamiento_dir, "Entrenamiento_LBPH.xml")

    if not os.path.exists(modelo_path):
        print("  [!] No se encontró el modelo entrenado.")
        print("  Por favor ejecute primero la opción 2.")
        return

    print("  Modelo encontrado. Iniciando cámara...")
    print("  Presione Q para salir del reconocimiento.")
    confirmar = input("\n  ¿Desea continuar? (s/n): ").strip().lower()
    if confirmar != "s":
        print("  Reconocimiento cancelado.")
        return

def main():
    working = True
    print("\n  Bienvenido al sistema de reconocimiento facial.")

    while working:
        print("\n" + "="*50)
        print("   SISTEMA DE RECONOCIMIENTO FACIAL")
        print("="*50)
        print("  1 - Capturar fotos de entrenamiento")
        print("  2 - Entrenar modelo")
        print("  3 - Iniciar reconocimiento facial")
        print("  4 - Salir")
        print("="*50)

        opcion = input("  Seleccione una opción: ").strip()

        if opcion == "1":
            nombre = input("  Ingresa el nombre de la persona: ").strip() or "persona_sin_nombre"
            from Entrenamiento import toma_de_fotos
            toma_de_fotos.iniciar(nombre)

        elif opcion == "2":
            from Entrenamiento import training
            training.iniciar()

        elif opcion == "3":
            from App import logic
            logic.iniciar()

        elif opcion == "4":
            working = False
            print("\n  Hasta luego.\n")

        else:
            print("\n  [!] Opción inválida.")

    sys.exit(0)