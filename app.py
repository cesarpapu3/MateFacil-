# ============================================================
#  MateFácil - App de matemáticas paso a paso
#  Python + Streamlit (la pantalla) + SymPy (las matemáticas)
#
#  Cómo se abre:   python -m streamlit run app.py
# ============================================================
import base64
import io
import json
import math
import os
import re
import statistics

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps
import sympy as sp
from sympy import (
    Abs, E, Eq, FiniteSet, I, Integral, Interval, Poly, Symbol, N, acos,
    asin, atan, binomial, cbrt, ceiling, cos, cosh, cot, csc, diff, exp,
    expand, factorial, factor, floor, integrate, lambdify, latex, limit,
    log, nan, oo, pi, S, sec, sin, sinh, simplify, solve, solveset, sqrt,
    tan, tanh, trigsimp, zoo,
)
from sympy.calculus.util import continuous_domain
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr,
    standard_transformations,
)

# Esto debe ser lo primero que Streamlit ejecute
st.set_page_config(page_title="MateFácil", page_icon="🧮")


# ============================================================
#  1. CONFIGURACIÓN
# ============================================================
# IA de visión en la nube. La clave se configura en st.secrets o GEMINI_API_KEY.
MODELO_IA = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
URL_GEMINI = f"https://generativelanguage.googleapis.com/v1beta/models/{MODELO_IA}:generateContent"

TEMAS = [
    "Aritmética", "Álgebra", "Ecuación lineal", "Ecuación cuadrática",
    "Funciones", "Derivadas", "Integrales", "Cálculo (límites)",
    "Trigonometría", "Geometría", "Estadística",
]

# Ejemplo en gris que aparece dentro de la caja de texto
EJEMPLOS = {
    "Aritmética": "3/4 + 2/5 * (6 - 1)",
    "Álgebra": "x^2 - 9",
    "Ecuación lineal": "2x + 3 = 11",
    "Ecuación cuadrática": "x^2 - 5x + 6 = 0",
    "Funciones": "x^2 - 4",
    "Derivadas": "x^3 + 2x",
    "Integrales": "3x^2 + 2x",
    "Cálculo (límites)": "sin(x)/x",
    "Trigonometría": "sin(30°) + cos(60°)",
    "Estadística": "4, 8, 15, 16, 23, 42",
}

# La IA devuelve campos separados: nunca mezcla límites, función ni respuesta impresa.
INSTRUCCION_FOTO = """Eres un lector experto de ejercicios escolares de matemáticas.
Analiza la imagen y devuelve ÚNICAMENTE un objeto JSON válido, sin Markdown.
No resuelvas nada ni inventes símbolos. Copia exactamente los signos, cifras,
exponentes, fracciones y unidades que puedas distinguir. Si hay varios ejercicios,
lee el primero completo y más destacado. Si un dato no se distingue, deja ese campo
vacío y explica la duda en 'duda'. La confianza va de 0 a 1.

Usa exactamente estas claves:
{
  "tema": "Aritmética|Álgebra|Ecuación lineal|Ecuación cuadrática|Funciones|Derivadas|Integrales|Cálculo (límites)|Trigonometría|Geometría|Estadística",
  "expresion": "contenido matemático que MateFácil debe resolver",
  "variable": "x",
  "accion": "",
  "orden_derivada": 1,
  "punto_evaluacion": "",
  "punto_limite": "",
  "lado_limite": "Ambos lados",
  "es_definida": false,
  "limite_inferior": "",
  "limite_superior": "",
  "confianza_limites": 0.0,
  "lectura_integral": "",
  "resultado_indicado": "",
  "figura": "",
  "datos_geometria": {},
  "confianza": 0.0,
  "duda": ""
}

REGLAS CRÍTICAS:
1. INTEGRALES: identifica por separado función, límite inferior (el número DE ABAJO),
   límite superior (el número DE ARRIBA) y cualquier resultado impreso después de dx.
   Ejemplo visual: integral con 2 abajo, 1 arriba, integrando x y luego '= 1/2':
   tema='Integrales', expresion='x', es_definida=true, limite_inferior='2',
   limite_superior='1', confianza_limites=1.0, resultado_indicado='1/2'.
   NO intercambies los límites: el inferior va DEBAJO y el superior va ENCIMA.
   La respuesta que aparece DESPUÉS de dx nunca es un límite. Si un límite no
   es claramente visible, deja ese campo vacío; NUNCA inventes 0 ni 1 como valores
   predeterminados. Si no hay límites, es_definida=false. No agregues '+ C' a expresion.
2. ARITMÉTICA: si aparece '25 + 18 = 43', expresa '25 + 18' en expresion y '43'
   en resultado_indicado. No confundas una igualdad de comprobación con ecuación.
3. ECUACIONES: conserva los dos lados y el signo '=' dentro de expresion.
4. DERIVADAS: expresa solamente la función que se deriva, sin el operador d/dx;
   conserva el orden si se ve (primera, segunda, tercera) como pista en duda si hace falta.
5. FUNCIONES: si aparece f(x)=..., expresa lo que está a la derecha del igual.
6. LÍMITES: expresa solamente la función en expresion y llena punto_limite con el valor
   al que tiende x (por ejemplo '0'); llena lado_limite con 'Ambos lados', 'Izquierda'
   o 'Derecha' según el símbolo de aproximación que aparezca.
7. DERIVADAS: llena orden_derivada con 1, 2 o 3 cuando el enunciado indique el orden.
8. FUNCIONES: si se pide evaluar en un punto, llena punto_evaluacion.
9. TRIGONOMETRÍA: conserva el símbolo de grados ° cuando aparezca; usa sin, cos, tan.
10. ESTADÍSTICA: expresion debe ser una lista numérica separada por comas; usa punto decimal.
11. GEOMETRÍA: figura debe ser el nombre de una figura soportada. datos_geometria debe ser
   un objeto con medidas numéricas y nombres claros: lado, base, altura, radio, base_mayor,
   base_menor, lado_a, lado_b, lado_c, cateto_a, cateto_b, hipotenusa, largo, ancho, arista.
   No inventes una medida que no aparezca.
12. Para expresiones usa texto plano: ^ potencias, * multiplicación, / división,
    sqrt(...) raíz, abs(...) valor absoluto, porcentajes como 25/100, pi para π, sen se escribe sin. Fracciones como (a)/(b).
13. El tema debe corresponder a la naturaleza real del ejercicio, no a palabras decorativas.
"""

# Reglas de conversión: 3x -> 3*x, x^2 -> x**2.
REGLAS = standard_transformations + (
    convert_xor, implicit_multiplication_application,
)

SIMBOLOS = {
    "×": "*", "·": "*", "⋅": "*", "÷": "/", "−": "-", "–": "-",
    "²": "**2", "³": "**3", "⁴": "**4", "⁵": "**5",
    "⁶": "**6", "⁷": "**7", "⁸": "**8", "⁹": "**9",
    "π": "pi", "∞": "oo", "√": "sqrt", "°": "*pi/180", "[": "(", "]": ")",
}

NOMBRES_ES = {
    "sen": "sin", "tg": "tan", "ctg": "cot", "arcsen": "asin",
    "arcsin": "asin", "arccos": "acos", "arctan": "atan",
    "raiz": "sqrt", "raíz": "sqrt", "ln": "log",
}

FUNCIONES_SIMBOLICAS = {
    "sin": sin, "cos": cos, "tan": tan, "cot": cot, "sec": sec, "csc": csc,
    "asin": asin, "acos": acos, "atan": atan, "sinh": sinh, "cosh": cosh,
    "tanh": tanh, "sqrt": sqrt, "cbrt": cbrt, "log": log, "exp": exp,
    "abs": Abs, "factorial": factorial, "floor": floor, "ceiling": ceiling,
    "binomial": binomial,
}
CONSTANTES_SIMBOLICAS = {"e": E, "pi": pi, "oo": oo, "i": I}
PALABRAS_PERMITIDAS = set(FUNCIONES_SIMBOLICAS) | set(CONSTANTES_SIMBOLICAS) | {
    "theta", "alpha", "beta", "gamma", "delta", "lambda", "mu", "sigma",
}

class ErrorDeEjercicio(Exception):
    """Error con un mensaje pensado para que lo lea la persona."""


def _grupo_latex(texto, inicio):
    """Lee un grupo {...} de LaTeX respetando llaves anidadas."""
    while inicio < len(texto) and texto[inicio].isspace():
        inicio += 1
    if inicio >= len(texto):
        return "", inicio
    if texto[inicio] != "{":
        return texto[inicio], inicio + 1
    profundidad = 0
    for j in range(inicio, len(texto)):
        if texto[j] == "{":
            profundidad += 1
        elif texto[j] == "}":
            profundidad -= 1
            if profundidad == 0:
                return texto[inicio + 1:j], j + 1
    raise ErrorDeEjercicio("La fracción o raíz de la foto tiene llaves incompletas.")


def convertir_latex(texto):
    """Convierte comandos LaTeX habituales a texto matemático."""
    t = texto
    t = t.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    # Procesa fracciones anidadas desde dentro, sin romper numeradores compuestos.
    while r"\frac" in t:
        pos = t.find(r"\frac")
        a, p1 = _grupo_latex(t, pos + 5)
        b, p2 = _grupo_latex(t, p1)
        t = t[:pos] + f"(({a})/({b}))" + t[p2:]
    # Raíces con grupo.
    while r"\sqrt" in t:
        pos = t.find(r"\sqrt")
        grupo, fin = _grupo_latex(t, pos + 5)
        t = t[:pos] + f"sqrt({grupo})" + t[fin:]
    reemplazos = {
        r"\left": "", r"\right": "", r"\cdot": "*", r"\times": "*",
        r"\div": "/", r"\pi": "pi", r"\infty": "oo", r"\sin": "sin",
        r"\cos": "cos", r"\tan": "tan", r"\ln": "log", r"\log": "log",
        r"\,": "", r"\!": "", r"\;": "", r"\:": "",
        r"\displaystyle": "", r"\mathrm": "", r"\text": "",
    }
    for viejo, nuevo in reemplazos.items():
        t = t.replace(viejo, nuevo)
    t = t.replace("\\", "").replace("{", "(").replace("}", ")")
    return t


def limpiar(texto):
    """Normaliza notación manuscrita, símbolos Unicode y fragmentos LaTeX."""
    t = convertir_latex(str(texto).strip().lower())
    t = re.sub(r"√\s*(\d+(?:\.\d+)?|[a-z]+)", r"sqrt(\1)", t)
    for viejo, nuevo in SIMBOLOS.items():
        t = t.replace(viejo, nuevo)
    for viejo, nuevo in NOMBRES_ES.items():
        t = re.sub(rf"(?<![a-z]){re.escape(viejo)}(?![a-z])", nuevo, t)
    t = re.sub(r"\b(?:write|answer|exercise|transcription|respuesta|ejercicio)\s*[:：-]?\s*", "", t, count=1)
    t = t.replace("−", "-").replace("·", "*")
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    # Los porcentajes se convierten a una fracción antes de llegar al parser.
    t = re.sub(r"(?<![a-z0-9_.])(\d+(?:\.\d+)?)\s*%", r"(\1/100)", t)
    # Las barras verticales en una expresión suelen representar valor absoluto.
    t = re.sub(r"\|([^|]+)\|", r"abs(\1)", t)
    return t.strip()


def leer(texto, evaluar=True):
    """Convierte notación matemática común a una expresión simbólica validada."""
    t = limpiar(texto)
    t = re.sub(r"^\s*(?:the\s+)?(?:integral|exercise)\s+(?:is|of)\s+", "", t)
    if len(t) > 500:
        raise ErrorDeEjercicio("El ejercicio es demasiado largo. Separa los pasos o toma una foto más cercana.")
    if "=" in t:
        raise ErrorDeEjercicio("Usa una sola expresión en este campo; la igualdad se procesa en el tema correspondiente.")
    # La lista cerrada de caracteres evita atributos, llamadas arbitrarias y sintaxis Python.
    if not re.fullmatch(r"[0-9a-z_\s+\-*/^().,!%]*", t):
        raise ErrorDeEjercicio("Hay símbolos que no reconozco. Usa números, letras y signos matemáticos habituales.")
    palabras = re.findall(r"[a-z_]+", t)
    local = dict(FUNCIONES_SIMBOLICAS)
    local.update(CONSTANTES_SIMBOLICAS)
    for palabra in palabras:
        if palabra in local:
            continue
        if palabra in PALABRAS_PERMITIDAS:
            continue
        if len(palabra) == 1:
            local[palabra] = Symbol(palabra)
        elif palabra in {"theta", "alpha", "beta", "gamma", "delta", "lambda", "mu", "sigma"}:
            local[palabra] = Symbol(palabra)
        else:
            raise ErrorDeEjercicio(f"No reconozco «{palabra}». Revisa la foto o escribe la expresión con variables como x, y o z.")
    if not t:
        raise ErrorDeEjercicio("Escribe el ejercicio en la caja de texto o reconoce una fotografía.")
    try:
        return parse_expr(t, local_dict=local, transformations=REGLAS, evaluate=evaluar)
    except Exception as error:
        raise ErrorDeEjercicio(
            f"No entendí «{texto}». Revisa los paréntesis, exponentes y signos."
        ) from error

def partir_ecuacion(texto):
    """'2x + 3 = 11' -> (2x + 3, 11)"""
    partes = limpiar(texto).split("=")
    if len(partes) != 2 or not partes[0].strip() or not partes[1].strip():
        raise ErrorDeEjercicio("Escribe una ecuación con un solo signo =. "
                               "Ejemplo: 2x + 3 = 11")
    return leer(partes[0]), leer(partes[1])


def lado_derecho(texto):
    """Si escribieron 'f(x) = x^2', nos quedamos solo con 'x^2'."""
    return texto.split("=")[-1] if "=" in texto else texto


def variable_de(expresion):
    """Devuelve la letra con la que se trabaja (x si existe)."""
    letras = sorted(expresion.free_symbols, key=lambda s: s.name)
    if Symbol("x") in letras or not letras:
        return Symbol("x")
    return letras[0]


# ============================================================
#  3. AYUDAS PARA MOSTRAR RESULTADOS
# ============================================================
def paso(titulo, expresion=None):
    """Muestra un título en negrita y, si hay, una fórmula debajo."""
    st.markdown(f"**{titulo}**")
    if expresion is not None:
        st.latex(expresion if isinstance(expresion, str) else latex(expresion))


def ecuacion_latex(izquierda, derecha):
    return rf"{latex(izquierda)} = {latex(derecha)}"


def mostrar_igualdad(nombre, valor):
    """Muestra 'x = 8/3 ≈ 2.66667' (el decimal solo si hace falta)."""
    texto = rf"{nombre} = {latex(valor)}"
    if valor.is_number and valor.is_real and not valor.is_Integer:
        texto += rf" \approx {latex(N(valor, 6))}"
    st.latex(texto)


def fmt(numero):
    """Quita ceros de más: 12.5000 -> 12.5 y 4.0 -> 4"""
    return f"{numero:.4f}".rstrip("0").rstrip(".")


# ============================================================
#  4. LECTURA DE FOTOS CON IA EN LA NUBE (GEMINI)
# ============================================================
def obtener_clave_gemini():
    """Obtiene la clave privada desde Streamlit Secrets o variable de entorno."""
    try:
        clave = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        clave = ""
    return clave or os.getenv("GEMINI_API_KEY", "")


def obtener_modelo_gemini():
    try:
        elegido = st.secrets.get("GEMINI_MODEL", "")
    except Exception:
        elegido = ""
    return elegido or os.getenv("GEMINI_MODEL", MODELO_IA)


def normalizar_tema_ia(nombre):
    """Mapea variantes de acentos y nombres devueltos por Gemini a TEMAS."""
    clave = re.sub(r"[^a-z]", "", str(nombre or "").lower().translate(
        str.maketrans("áéíóúü", "aeiouu")))
    equivalencias = {
        "aritmetica": "Aritmética", "algebra": "Álgebra",
        "ecuacionlineal": "Ecuación lineal", "lineal": "Ecuación lineal",
        "ecuacioncuadratica": "Ecuación cuadrática", "cuadratica": "Ecuación cuadrática",
        "funciones": "Funciones", "funcion": "Funciones",
        "derivadas": "Derivadas", "derivada": "Derivadas",
        "integrales": "Integrales", "integral": "Integrales",
        "limites": "Cálculo (límites)", "calculo": "Cálculo (límites)", "calculolimites": "Cálculo (límites)", "limitescalculo": "Cálculo (límites)",
        "trigonometria": "Trigonometría", "geometria": "Geometría",
        "estadistica": "Estadística",
    }
    return equivalencias.get(clave)


def _texto_json_gemini(datos):
    """Extrae el texto JSON de la respuesta de Gemini, con errores legibles."""
    try:
        candidato = datos["candidates"][0]
        partes = candidato["content"]["parts"]
        return " ".join(parte.get("text", "") for parte in partes).strip()
    except (KeyError, IndexError, TypeError):
        razon = (datos.get("promptFeedback") or {}).get("blockReason")
        if razon:
            raise RuntimeError(f"Gemini no pudo procesar la imagen (bloqueo: {razon}).")
        raise RuntimeError("Gemini respondió sin una transcripción legible. Prueba con una foto más clara.")


def verificar_limites_integral(bytes_imagen):
    """Segunda lectura enfocada SOLO en los límites; devuelve None si falla."""
    clave = obtener_clave_gemini()
    if not clave:
        return None
    instruccion = r"""Lee únicamente los límites de la integral definida que aparece en la imagen.
NO resuelvas la integral. NO uses el resultado escrito después de dx como límite.
El límite inferior es el número pequeño situado DEBAJO del símbolo integral.
El límite superior es el número situado ENCIMA del símbolo integral.
Mira con cuidado los dos lugares y conserva exactamente sus cifras y signos.
Nunca supongas 0 o 1 por defecto. Si un número no se distingue con claridad,
devuelve una cadena vacía para ese límite y reduce confianza_limites.
Si no hay números en las posiciones de límites, es_definida=false.
Devuelve SOLO JSON válido con esta forma:
{"es_definida":true,"limite_inferior":"2","limite_superior":"1",
 "confianza_limites":0.98,"lectura_integral":"integral de 2 abajo a 1 arriba de x dx"}
"""
    try:
        imagen = ImageOps.exif_transpose(Image.open(io.BytesIO(bytes_imagen))).convert("RGB")
        imagen.thumbnail((1800, 1800))
        buffer = io.BytesIO()
        imagen.save(buffer, format="JPEG", quality=94, optimize=True)
        imagen_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
        payload = {
            "contents": [{"parts": [
                {"text": instruccion},
                {"inline_data": {"mime_type": "image/jpeg", "data": imagen_b64}},
            ]}],
            "generationConfig": {"maxOutputTokens": 300, "responseMimeType": "application/json"},
        }
        respuesta = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{obtener_modelo_gemini()}:generateContent",
            headers={"x-goog-api-key": clave}, json=payload, timeout=(15, 90),
        )
        if respuesta.status_code != 200:
            return None
        datos = respuesta.json()
        lectura = json.loads(_texto_json_gemini(datos))
        if not isinstance(lectura, dict):
            return None
        definida = lectura.get("es_definida", False)
        definida = (definida is True) or (str(definida).strip().lower() in {"true", "si", "sí", "1"})
        inferior = lectura.get("limite_inferior")
        superior = lectura.get("limite_superior")
        try:
            confianza = max(0.0, min(1.0, float(lectura.get("confianza_limites", 0.0))))
        except (TypeError, ValueError):
            confianza = 0.0
        return {
            "es_definida": definida,
            "limite_inferior": "" if inferior is None else str(inferior).strip(),
            "limite_superior": "" if superior is None else str(superior).strip(),
            "confianza_limites": confianza,
            "lectura_integral": str(lectura.get("lectura_integral") or "").strip(),
        }
    except Exception:
        # El primer reconocimiento sigue disponible; nunca se debe perder la foto
        # completa por un fallo temporal de esta comprobación adicional.
        return None


def _anexar_duda(resultado, mensaje):
    actual = str(resultado.get("duda") or "").strip()
    resultado["duda"] = (actual + " " + mensaje).strip()


def _combinar_limites_integral(resultado, verificacion):
    """No permite que valores 0/1 predeterminados se conviertan en límites reales."""
    primero_definida = bool(resultado.get("es_definida"))
    primero_a = str(resultado.get("limite_inferior") or "").strip()
    primero_b = str(resultado.get("limite_superior") or "").strip()

    if verificacion is None:
        if primero_definida or primero_a or primero_b:
            resultado["es_definida"] = True
            resultado["limite_inferior"] = ""
            resultado["limite_superior"] = ""
            _anexar_duda(resultado, "No se pudieron verificar visualmente los límites. Escríbelos o vuelve a tomar la foto; no se usarán límites predeterminados.")
        else:
            resultado["es_definida"] = False
        return

    verif_definida = verificacion["es_definida"]
    verif_a = verificacion["limite_inferior"]
    verif_b = verificacion["limite_superior"]
    confianza = verificacion["confianza_limites"]

    # Solo se aceptan automáticamente si ambas lecturas independientes coinciden.
    # Una confianza alta de Gemini no garantiza que la posición visual se haya leído bien.
    if (primero_definida and primero_a and primero_b and verif_definida
            and verif_a and verif_b and confianza >= 0.70
            and primero_a == verif_a and primero_b == verif_b):
        resultado["es_definida"] = True
        resultado["limite_inferior"] = primero_a
        resultado["limite_superior"] = primero_b
        resultado["confianza_limites"] = confianza
        resultado["lectura_integral"] = verificacion.get("lectura_integral", "")
        return

    if verif_definida and primero_definida and primero_a and primero_b and verif_a and verif_b:
        resultado["es_definida"] = True
        resultado["limite_inferior"] = ""
        resultado["limite_superior"] = ""
        _anexar_duda(resultado, f"Las dos lecturas no coincidieron (primera: abajo {primero_a}, arriba {primero_b}; segunda: abajo {verif_a}, arriba {verif_b}). Escribe los límites manualmente.")
        return

    if verif_definida:
        # La IA detectó integral definida, pero no pudo leer ambos números con seguridad.
        resultado["es_definida"] = True
        resultado["limite_inferior"] = ""
        resultado["limite_superior"] = ""
        _anexar_duda(resultado, "Se detectó una integral con límites, pero no se pudieron distinguir ambos números. Revísalos manualmente antes de resolver.")
        return

    # Si una lectura dice que hay límites y la otra que no, se detiene el cálculo
    # en vez de elegir silenciosamente o inventar 0 y 1.
    if primero_definida or primero_a or primero_b:
        resultado["es_definida"] = True
        resultado["limite_inferior"] = ""
        resultado["limite_superior"] = ""
        _anexar_duda(resultado, "Las dos lecturas no coincidieron sobre los límites de la integral. Confírmalos manualmente; se bloquea el cálculo automático para evitar un resultado incorrecto.")
    else:
        resultado["es_definida"] = False
        resultado["limite_inferior"] = ""
        resultado["limite_superior"] = ""


def pedir_a_la_ia(bytes_imagen):
    """Envía la foto a Gemini y devuelve campos matemáticos estructurados."""
    clave = obtener_clave_gemini()
    if not clave:
        raise RuntimeError(
            "Falta configurar GEMINI_API_KEY. Tu clave debe permanecer en Streamlit Cloud > App settings > Secrets."
        )
    try:
        imagen = ImageOps.exif_transpose(Image.open(io.BytesIO(bytes_imagen))).convert("RGB")
    except Exception as error:
        raise RuntimeError("No pude abrir la imagen. Usa una foto JPG o PNG.") from error
    if imagen.width < 250 or imagen.height < 150:
        raise RuntimeError("La imagen es demasiado pequeña. Toma una foto más cercana y nítida.")

    # Mantiene legibilidad de símbolos pequeños y limita el peso de la petición.
    imagen.thumbnail((1800, 1800))
    buffer = io.BytesIO()
    imagen.save(buffer, format="JPEG", quality=90, optimize=True)
    imagen_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    payload = {
        "contents": [{"parts": [
            {"text": INSTRUCCION_FOTO},
            {"inline_data": {"mime_type": "image/jpeg", "data": imagen_b64}},
        ]}],
        "generationConfig": {
            # Gemini 3.8 ya administra el muestreo; se omiten temperature y topP.
            "maxOutputTokens": 1000,
            "responseMimeType": "application/json",
        },
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{obtener_modelo_gemini()}:generateContent"
    try:
        respuesta = requests.post(
            url, headers={"x-goog-api-key": clave}, json=payload,
            timeout=(15, 120),
        )
    except requests.exceptions.Timeout as error:
        raise RuntimeError("La IA tardó demasiado. Intenta con una foto recortada que muestre un solo ejercicio.") from error
    except requests.exceptions.RequestException as error:
        raise RuntimeError("No se pudo conectar con la IA. Revisa tu conexión a internet.") from error

    if respuesta.status_code == 400:
        detalle = respuesta.text[:250]
        raise RuntimeError(f"Gemini rechazó la petición. Revisa el modelo o el formato de la foto. Detalle: {detalle}")
    if respuesta.status_code in (401, 403):
        raise RuntimeError("La clave de Gemini no es válida o no tiene permiso. No compartas la clave; revísala en Secrets.")
    if respuesta.status_code == 404:
        raise RuntimeError("El modelo de Gemini configurado no está disponible. Usa gemini-3.8-flash en GEMINI_MODEL o elimina esa opción para usar el predeterminado.")
    if respuesta.status_code == 429:
        raise RuntimeError("Gemini alcanzó temporalmente su límite de solicitudes. Intenta de nuevo más tarde.")
    if respuesta.status_code >= 500:
        raise RuntimeError("El servicio de Gemini está temporalmente ocupado. Intenta de nuevo en un momento.")
    if respuesta.status_code != 200:
        raise RuntimeError(f"Error de Gemini (HTTP {respuesta.status_code}): {respuesta.text[:250]}")

    try:
        datos = respuesta.json()
        texto = _texto_json_gemini(datos)
        texto = re.sub(r"^\s*```(?:json)?\s*|\s*```$", "", texto).strip()
        resultado = json.loads(texto)
    except RuntimeError:
        raise
    except (ValueError, TypeError) as error:
        raise RuntimeError("La IA leyó la foto, pero su respuesta no tuvo un formato válido. Vuelve a intentarlo.") from error

    if not isinstance(resultado, dict):
        raise RuntimeError("La IA no devolvió los datos en el formato esperado. Intenta otra foto.")
    resultado["tema"] = normalizar_tema_ia(resultado.get("tema")) or ""
    expresion_modelo = resultado.get("expresion")
    respuesta_modelo = resultado.get("resultado_indicado")
    resultado["expresion"] = "" if expresion_modelo is None else str(expresion_modelo).strip()
    resultado["resultado_indicado"] = "" if respuesta_modelo is None else str(respuesta_modelo).strip()
    resultado["variable"] = str(resultado.get("variable") or "x").strip() or "x"
    try:
        resultado["confianza"] = max(0.0, min(1.0, float(resultado.get("confianza", 0.0))))
    except (TypeError, ValueError):
        resultado["confianza"] = 0.0
    if not resultado["tema"]:
        raise RuntimeError("No pude identificar el tipo de ejercicio. Selecciona el tema manualmente y toma otra foto.")
    if resultado["tema"] != "Geometría" and not resultado["expresion"]:
        raise RuntimeError("Pude ver la foto, pero no distinguir la expresión matemática. Acércate y evita sombras.")
    if resultado["tema"] == "Integrales":
        valor_definida = resultado.get("es_definida", False)
        resultado["es_definida"] = (valor_definida is True) or (str(valor_definida).strip().lower() in {"true", "si", "sí", "1"})
        valor_inferior = resultado.get("limite_inferior")
        valor_superior = resultado.get("limite_superior")
        resultado["limite_inferior"] = "" if valor_inferior is None else str(valor_inferior).strip()
        resultado["limite_superior"] = "" if valor_superior is None else str(valor_superior).strip()
        if resultado["limite_inferior"] and resultado["limite_superior"]:
            resultado["es_definida"] = True
        # Segunda lectura independiente y enfocada en la posición de los límites.
        verificacion = verificar_limites_integral(bytes_imagen)
        _combinar_limites_integral(resultado, verificacion)
    resultado = normalizar_expresion_foto(resultado)
    if resultado["tema"] != "Geometría" and not resultado["expresion"]:
        raise RuntimeError("No pude separar la expresión matemática de la foto. Intenta con una imagen más cercana.")
    return resultado


def normalizar_expresion_foto(resultado):
    """Retira operadores diferenciales residuales y separa respuestas impresas."""
    tema = resultado.get("tema")
    valor_expresion = resultado.get("expresion")
    valor_respuesta = resultado.get("resultado_indicado")
    expresion = "" if valor_expresion is None else str(valor_expresion).strip()
    respuesta = "" if valor_respuesta is None else str(valor_respuesta).strip()

    # Recuperación: una respuesta tras dx es una comprobación, no parte del integrando.
    if tema == "Integrales" and "=" in expresion:
        partes = expresion.split("=", 1)
        if len(partes) == 2 and partes[1].strip():
            expresion = partes[0].strip()
            if not respuesta:
                respuesta = partes[1].strip()
    elif tema == "Aritmética" and "=" in expresion and not respuesta:
        partes = expresion.split("=", 1)
        if len(partes) == 2 and partes[1].strip():
            expresion, respuesta = partes[0].strip(), partes[1].strip()

    if tema == "Integrales":
        # Una transcripción imperfecta puede dejar el diferencial pegado a la función.
        diferencial = re.search(r"(?:\\,)?\s*\*?\s*d\s*([a-z])\s*$", expresion, flags=re.IGNORECASE)
        if diferencial:
            resultado["variable"] = diferencial.group(1).lower()
            expresion = expresion[:diferencial.start()].strip().rstrip("*· ")
        inferior = str(resultado.get("limite_inferior") if resultado.get("limite_inferior") is not None else "").strip()
        superior = str(resultado.get("limite_superior") if resultado.get("limite_superior") is not None else "").strip()
        if inferior and superior:
            resultado["es_definida"] = True

    if tema == "Derivadas":
        # Quita el operador cuando el OCR no siguió la instrucción de devolver solo f(x).
        operador = re.match(r"^\s*d\s*/\s*d\s*([a-z])\s*\(?\s*(.*)$", expresion, re.IGNORECASE)
        if operador:
            resultado["variable"] = operador.group(1).lower()
            expresion = operador.group(2).strip()
            if expresion.endswith(")"):
                expresion = expresion[:-1].rstrip()
        else:
            operador = re.match(r"^\s*d\s*[a-z]\s*/\s*d\s*([a-z])\s*\(?\s*(.*)$", expresion, re.IGNORECASE)
            if operador:
                resultado["variable"] = operador.group(1).lower()
                expresion = operador.group(2).strip()
                if expresion.endswith(")"):
                    expresion = expresion[:-1].rstrip()
        expresion = re.sub(r"^\s*(?:deriva|derivar|derivada de)\s+", "", expresion, flags=re.IGNORECASE)

    resultado["expresion"] = expresion
    resultado["resultado_indicado"] = respuesta
    return resultado


def _numero_geometria(valor):
    """Acepta solo medidas numéricas sencillas; no ejecuta texto de la IA."""
    if isinstance(valor, (int, float)):
        return float(valor)
    try:
        return float(str(valor).replace(",", ".").strip())
    except (TypeError, ValueError):
        return None


def aplicar_datos_geometria(datos):
    figura = str(datos.get("figura") or "").strip().lower()
    figura = figura.translate(str.maketrans("áéíóúü", "aeiouu"))
    figura = re.sub(r"\s+", " ", figura)
    aliases = {
        "cuadrado": "Cuadrado", "rectangulo": "Rectángulo",
        "triangulo": "Triángulo (base y altura)",
        "triangulo base altura": "Triángulo (base y altura)",
        "triangulo (base y altura)": "Triángulo (base y altura)",
        "triangulo tres lados": "Triángulo (tres lados)",
        "triangulo (tres lados)": "Triángulo (tres lados)",
        "circulo": "Círculo", "trapecio": "Trapecio",
        "pitagoras": "Teorema de Pitágoras", "teorema de pitagoras": "Teorema de Pitágoras",
        "cubo": "Cubo", "prisma": "Caja (prisma rectangular)",
        "caja": "Caja (prisma rectangular)", "caja (prisma rectangular)": "Caja (prisma rectangular)",
        "prisma rectangular": "Caja (prisma rectangular)", "cilindro": "Cilindro", "cono": "Cono", "esfera": "Esfera",
    }
    tema_figura = aliases.get(figura)
    if tema_figura:
        st.session_state["figura_geo"] = tema_figura
    valores = datos.get("datos_geometria") or {}
    if not isinstance(valores, dict):
        valores = {}
    aliases_datos = {
        "lado": "geo_lado", "base": "geo_base", "altura": "geo_altura",
        "radio": "geo_radio", "base_mayor": "geo_base_mayor", "base_menor": "geo_base_menor",
        "lado_a": "geo_lado_a", "lado_b": "geo_lado_b", "lado_c": "geo_lado_c",
        "cateto_a": "geo_cateto_a", "cateto_b": "geo_cateto_b", "hipotenusa": "geo_hipotenusa",
        "largo": "geo_largo", "ancho": "geo_ancho", "arista": "geo_arista",
    }
    guardados = {}
    for clave, destino in aliases_datos.items():
        numero = _numero_geometria(valores.get(clave))
        if numero is not None and math.isfinite(numero) and numero >= 0:
            st.session_state[destino] = numero
            guardados[clave] = numero
    st.session_state["datos_geometria_foto"] = guardados
    if "hipotenusa" in guardados and "cateto_a" in guardados:
        st.session_state["modo_pitagoras"] = "Un cateto"
    elif "cateto_a" in guardados and "cateto_b" in guardados:
        st.session_state["modo_pitagoras"] = "La hipotenusa"
    return bool(tema_figura), bool(guardados)


def leer_foto():
    """Lee la foto, cambia al tema detectado y rellena los campos pertinentes."""
    imagen = st.session_state.get("camara")
    if imagen is None:
        imagen = st.session_state.get("galeria")
    if imagen is None:
        st.session_state["aviso_foto"] = ("warning", "Primero toma o selecciona una fotografía.")
        return
    try:
        with st.spinner("MateFácil está analizando el ejercicio con IA..."):
            resultado = pedir_a_la_ia(imagen.getvalue())
        tema = resultado["tema"]
        st.session_state["tema"] = tema
        st.session_state["metadatos_foto"] = resultado
        if tema == "Geometría":
            st.session_state["datos_geometria_foto"] = {}
            figura_ok, medidas_ok = aplicar_datos_geometria(resultado)
            if not figura_ok or not medidas_ok:
                resultado["duda"] = (str(resultado.get("duda") or "") +
                    " No se pudo identificar con seguridad la figura o sus medidas; selecciona/revisa los campos manualmente.").strip()
        else:
            expresion = resultado["expresion"]
            # No conservar una respuesta/límites antiguos de otra fotografía.
            st.session_state["ejercicio"] = expresion
            st.session_state["resultado_indicado_foto"] = resultado.get("resultado_indicado", "")
            st.session_state["variable_foto"] = resultado.get("variable", "x")
            if tema == "Funciones":
                valor_punto = resultado.get("punto_evaluacion")
                st.session_state["valor_funcion"] = "" if valor_punto is None else str(valor_punto)
            if tema == "Derivadas":
                try:
                    st.session_state["orden_derivada"] = max(1, min(3, int(resultado.get("orden_derivada", 1))))
                except (TypeError, ValueError):
                    st.session_state["orden_derivada"] = 1
                valor_punto = resultado.get("punto_evaluacion")
                st.session_state["punto_derivada"] = "" if valor_punto is None else str(valor_punto)
            if tema == "Cálculo (límites)":
                st.session_state["punto_limite"] = str(resultado.get("punto_limite") if resultado.get("punto_limite") is not None else "0")
                if resultado.get("lado_limite") in {"Ambos lados", "Izquierda", "Derecha"}:
                    st.session_state["lado_limite"] = resultado["lado_limite"]
            if tema == "Álgebra":
                accion = resultado.get("accion")
                if accion not in {"Resolver ecuación", "Sistema de ecuaciones", "Simplificar", "Factorizar", "Expandir"}:
                    accion = "Resolver ecuación" if "=" in expresion else "Simplificar"
                st.session_state["accion_algebra"] = accion
            if tema == "Trigonometría":
                st.session_state["accion_trig"] = "Resolver ecuación" if "=" in expresion else "Evaluar o simplificar"
            if tema == "Integrales":
                definida = resultado.get("es_definida", False)
                st.session_state["integral_definida"] = definida
                # No rellenar nunca con 0 y 1: solo se muestran límites leídos de la foto.
                st.session_state["limite_inferior_integral"] = resultado.get("limite_inferior", "") if definida else ""
                st.session_state["limite_superior_integral"] = resultado.get("limite_superior", "") if definida else ""
                st.session_state["confirmar_limites_integral"] = False
        confianza = resultado.get("confianza", 0.0)
        duda = str(resultado.get("duda") or "").strip()
        if confianza < 0.65 or duda:
            mensaje = "Foto reconocida, pero hay datos que debes revisar antes de resolver."
            if duda:
                mensaje += " Duda detectada: " + duda
            st.session_state["aviso_foto"] = ("warning", mensaje)
        else:
            st.session_state["aviso_foto"] = (
                "success", f"Foto reconocida como {tema}. Revisa los datos y pulsa «Resolver»."
            )
    except Exception as error:
        st.session_state["aviso_foto"] = ("error", str(error))
# ============================================================
#  5. LOS TEMAS (cada uno es una función)
# ============================================================
# ---------- Aritmética ----------
def tema_aritmetica(texto, respuesta_indicada=""):
    """Resuelve una operación; si hay =, comprueba la igualdad en lugar de rechazarla."""
    if texto.count("=") > 1:
        raise ErrorDeEjercicio("La operación debe tener como máximo un signo =.")
    escrita = None
    if "=" in texto:
        izquierda, derecha = texto.split("=", 1)
        if not izquierda.strip() or not derecha.strip():
            raise ErrorDeEjercicio("Completa ambos lados de la igualdad. Ejemplo: 25 + 18 = 43")
        operacion = leer(izquierda, evaluar=False)
        escrita = leer(derecha)
        if operacion.free_symbols or escrita.free_symbols:
            raise ErrorDeEjercicio("Aritmética trabaja con números. Para expresiones con letras usa Álgebra.")
        resultado = simplify(operacion)
        valor_escrito = simplify(escrita)
    else:
        operacion = leer(texto, evaluar=False)
        resultado = leer(texto)
        if resultado.free_symbols:
            raise ErrorDeEjercicio("Hay letras en la operación. Para eso usa Álgebra.")
        if respuesta_indicada:
            escrita = leer(respuesta_indicada)
            if escrita.free_symbols:
                escrita = None
            valor_escrito = simplify(escrita) if escrita is not None else None
        else:
            valor_escrito = None
    if resultado.has(zoo) or resultado.has(nan):
        raise ErrorDeEjercicio("La operación no está definida: puede haber una división entre cero.")
    paso("Operación:", operacion)
    paso("Resultado calculado:", resultado)
    if not resultado.is_Integer:
        paso("En decimales:", N(resultado, 10))
    if escrita is not None:
        paso("Resultado que aparece escrito en el ejercicio:", escrita)
        if simplify(resultado - valor_escrito) == 0:
            st.success("La igualdad es correcta. ✅")
        else:
            st.warning(f"La igualdad no es correcta. El resultado calculado es {latex(resultado)}.")


# ---------- Álgebra ----------
def tema_algebra(texto, accion):
    if accion == "Resolver ecuación":
        izq, der = partir_ecuacion(texto)
        diferencia = izq - der
        v = variable_de(diferencia)
        paso("Ecuación:", ecuacion_latex(izq, der))
        if simplify(diferencia) == 0:
            st.info("Se cumple para cualquier valor: tiene infinitas soluciones.")
            return
        soluciones = solve(diferencia, v)
        if not soluciones:
            st.warning("Esta ecuación no tiene solución.")
            return
        paso("Soluciones:")
        for solucion in soluciones:
            mostrar_igualdad(latex(v), solucion)
    elif accion == "Sistema de ecuaciones":
        tema_sistema(texto)
    else:
        f = leer(texto)
        paso("Expresión:", f)
        if accion == "Simplificar":
            resultado = simplify(f)
        elif accion == "Factorizar":
            resultado = factor(f)
        else:
            resultado = expand(f)
        paso(f"{accion}:", resultado)


def tema_sistema(texto):
    lineas = [e for e in texto.replace("\n", ";").split(";") if e.strip()]
    ecuaciones = [partir_ecuacion(linea) for linea in lineas]
    if len(ecuaciones) < 2:
        raise ErrorDeEjercicio("Escribe al menos 2 ecuaciones separadas por punto y coma. "
                               "Ejemplo: x + y = 5 ; x - y = 1")
    paso("Sistema:")
    for izq, der in ecuaciones:
        st.latex(ecuacion_latex(izq, der))
    diferencias = [izq - der for izq, der in ecuaciones]
    letras = sorted(set().union(*[d.free_symbols for d in diferencias]),
                    key=lambda s: s.name)
    soluciones = solve(diferencias, letras, dict=True)
    if not soluciones:
        st.warning("El sistema no tiene solución.")
        return
    paso("Solución:")
    for solucion in soluciones:
        for letra, valor in solucion.items():
            mostrar_igualdad(latex(letra), valor)


# ---------- Ecuación lineal ----------
def tema_lineal(texto):
    izq, der = partir_ecuacion(texto)
    f = expand(izq - der)
    v = variable_de(f)
    paso("Ecuación original:", ecuacion_latex(izq, der))
    paso("1) Pasamos todo al lado izquierdo (igualamos a 0):", rf"{latex(f)} = 0")

    if f == 0:
        st.info("Se cumple siempre: tiene infinitas soluciones.")
        return
    if not f.free_symbols:
        st.warning("Es imposible (queda un número distinto de 0 igual a 0): no tiene solución.")
        return
    try:
        p = Poly(f, v)
    except Exception:
        raise ErrorDeEjercicio("Esto no parece una ecuación lineal.")
    if p.degree() != 1:
        st.warning(f"Esta ecuación es de grado {p.degree()}, no es lineal. "
                   "Prueba en 'Ecuación cuadrática' o en 'Álgebra'.")
        return

    a, b = p.all_coeffs()
    paso("2) Tiene la forma ax + b = 0, con:", rf"a = {latex(a)}, \quad b = {latex(b)}")
    paso("3) Pasamos b al otro lado (cambia de signo):", rf"{latex(a * v)} = {latex(-b)}")
    solucion = simplify(-b / a)
    paso("4) Dividimos entre a:")
    mostrar_igualdad(latex(v), solucion)

    izquierda_val = simplify(izq.subs(v, solucion))
    derecha_val = simplify(der.subs(v, solucion))
    if simplify(izquierda_val - derecha_val) == 0:
        st.success(f"Comprobación: con {latex(v)} = {solucion}, "
                   f"los dos lados valen {izquierda_val}. ✅")


# ---------- Ecuación cuadrática ----------
def tema_cuadratica(texto):
    izq, der = partir_ecuacion(texto)
    f = expand(izq - der)
    v = variable_de(f)
    paso("Ecuación original:", ecuacion_latex(izq, der))
    paso("1) La ordenamos en la forma ax² + bx + c = 0:", rf"{latex(f)} = 0")
    try:
        p = Poly(f, v)
    except Exception:
        raise ErrorDeEjercicio("Esto no parece una ecuación cuadrática.")
    if p.degree() != 2:
        st.warning(f"Esta ecuación es de grado {p.degree()}, no es cuadrática. "
                   "Prueba en 'Ecuación lineal' o en 'Álgebra'.")
        return
    a, b, c = p.all_coeffs()
    if not all(k.is_number and k.is_real for k in (a, b, c)):
        raise ErrorDeEjercicio("Usa solo números como coeficientes (sin otras letras).")

    paso("2) Identificamos los coeficientes:", rf"a = {latex(a)}, \quad b = {latex(b)}, \quad c = {latex(c)}")
    disc = b**2 - 4 * a * c
    paso("3) Calculamos el discriminante:",
         rf"\Delta = b^2 - 4ac = ({latex(b)})^2 - 4({latex(a)})({latex(c)}) = {latex(disc)}")
    paso("4) Usamos la fórmula general:", r"x = \frac{-b \pm \sqrt{\Delta}}{2a}")

    if disc > 0:
        st.markdown("Como Δ > 0, hay **dos soluciones reales distintas**:")
    elif disc == 0:
        st.markdown("Como Δ = 0, hay **una solución real (doble)**:")
    else:
        st.markdown("Como Δ < 0, **no hay soluciones reales**; las soluciones son complejas:")
    x1 = simplify((-b + sqrt(disc)) / (2 * a))
    x2 = simplify((-b - sqrt(disc)) / (2 * a))
    mostrar_igualdad("x_1", x1)
    if x2 != x1:
        mostrar_igualdad("x_2", x2)
    if disc >= 0 and factor(f) != f:
        paso("Forma factorizada:", rf"{latex(f)} = {latex(factor(f))}")


# ---------- Funciones ----------
def tema_funciones(texto, valor_txt, xmin, xmax):
    f = leer(lado_derecho(texto))
    v = variable_de(f)
    if len(f.free_symbols) > 1:
        raise ErrorDeEjercicio("Usa una sola letra en la función. Ejemplo: x^2 - 4")
    paso("Función:", rf"f({latex(v)}) = {latex(f)}")

    try:
        dominio = continuous_domain(f, v, S.Reals)
        paso("Dominio (valores de x permitidos):", latex(dominio))
    except Exception:
        st.caption("No pude calcular el dominio de esta función.")

    en_cero = f.subs(v, 0)
    if en_cero.is_real and en_cero.is_finite:
        paso("Corte con el eje y:", rf"f(0) = {latex(en_cero)}")
    raices = solveset(f, v, S.Reals)
    paso("Cortes con el eje x (raíces):", latex(raices))

    if valor_txt.strip():
        punto = leer(valor_txt)
        paso("Evaluación:", rf"f({latex(punto)}) = {latex(f.subs(v, punto))}")

    if xmin >= xmax:
        st.warning("En la gráfica, el valor mínimo debe ser menor que el máximo.")
        return
    try:
        funcion = lambdify(v, f, "numpy")
        xs = np.linspace(xmin, xmax, 400)
        with np.errstate(all="ignore"):
            ys = np.asarray(funcion(xs), dtype=float) * np.ones_like(xs)
        ys[~np.isfinite(ys)] = np.nan
        st.markdown("**Gráfica:**")
        st.line_chart(pd.DataFrame({f"f({v})": ys}, index=xs))
    except Exception:
        st.caption("No pude dibujar la gráfica de esta función.")


# ---------- Derivadas ----------
def regla_derivada(t, v):
    if not t.has(v):
        return "Regla: la derivada de una constante es 0."
    if t == v:
        return "Regla: la derivada de x es 1."
    if t.is_Pow and t.base == v and not t.exp.has(v):
        return "Regla de la potencia: la derivada de xⁿ es n·xⁿ⁻¹."
    if t.is_Mul:
        partes_con_v = [a for a in t.args if a.has(v)]
        if len(partes_con_v) == 1:
            return "Una constante que multiplica sale de la derivada; se deriva el resto."
        return "Regla del producto o del cociente."
    return "Se usa la derivada conocida de la función y la regla de la cadena."


def tema_derivadas(texto, orden, punto_txt):
    f = leer(lado_derecho(texto))
    v = variable_de(f)
    paso("Función:", rf"f({latex(v)}) = {latex(f)}")

    actual = f
    for n in range(1, orden + 1):
        nombre = "f" + "'" * n
        if n == 1:
            if actual.is_Add:
                st.markdown("**Derivamos término por término** "
                            "(la derivada de una suma es la suma de las derivadas):")
                for termino in actual.args:
                    st.latex(rf"\frac{{d}}{{d{latex(v)}}}\left({latex(termino)}\right) "
                             rf"= {latex(diff(termino, v))}")
                    st.caption(regla_derivada(termino, v))
            else:
                st.caption(regla_derivada(actual, v))
        actual = simplify(diff(actual, v))
        paso(f"{'Resultado' if n == orden else 'Paso'}:", rf"{nombre}({latex(v)}) = {latex(actual)}")

    if punto_txt.strip():
        punto = leer(punto_txt)
        paso("Evaluación:", rf"{nombre}({latex(punto)}) = {latex(actual.subs(v, punto))}")


# ---------- Integrales ----------
def regla_integral(t, v):
    if not t.has(v):
        return "Regla: la integral de una constante k es k·x."
    if t == v:
        return "Regla de la potencia: la integral de x es x²/2."
    if t.is_Pow and t.base == v and not t.exp.has(v):
        if t.exp == -1:
            return "La integral de 1/x es ln|x| (SymPy lo escribe como log(x))."
        return "Regla de la potencia: la integral de xⁿ es xⁿ⁺¹/(n+1)."
    if t.is_Mul and len([a for a in t.args if a.has(v)]) == 1:
        return "Una constante que multiplica sale de la integral."
    return "Se usa una integral conocida o un método (sustitución, por partes)."


def tema_integrales(texto, definida, limite_a, limite_b, respuesta_indicada="", limites_confirmados=False):
    f = leer(lado_derecho(texto))
    v = variable_de(f)
    paso("Función a integrar:", rf"\int \left({latex(f)}\right) d{latex(v)}")

    F = integrate(f, v)
    if F.has(Integral):
        raise ErrorDeEjercicio("No encontré una forma sencilla de integrar esto.")

    if f.is_Add:
        st.markdown("**Integramos término por término:**")
        for termino in f.args:
            st.latex(rf"\int {latex(termino)} \, d{latex(v)} = {latex(integrate(termino, v))}")
            st.caption(regla_integral(termino, v))
    else:
        st.caption(regla_integral(f, v))

    if not definida:
        paso("Resultado (C es la constante de integración):", rf"{latex(F)} + C")
        if respuesta_indicada:
            try:
                candidata = leer(respuesta_indicada)
                if simplify(diff(candidata, v) - f) == 0:
                    st.success("La respuesta que aparece en la foto sí es una antiderivada correcta. ✅")
                else:
                    st.warning("La respuesta escrita en la foto no coincide con la derivada de la función original. Revisa la transcripción.")
            except ErrorDeEjercicio:
                st.info(f"La foto también muestra una respuesta indicada: {respuesta_indicada}")
        return

    if not str(limite_a).strip() or not str(limite_b).strip():
        raise ErrorDeEjercicio("No resolveré esta integral todavía: falta escribir el límite de abajo o el de arriba. Revisa los dos campos; MateFácil no inventará valores.")
    if not limites_confirmados:
        raise ErrorDeEjercicio("Primero marca la casilla de confirmación: revisa que el límite inferior (abajo) y el superior (arriba) sean exactamente los de tu ejercicio.")
    a, b = leer(limite_a), leer(limite_b)
    if a.free_symbols or b.free_symbols or a.has(zoo) or a.has(nan) or b.has(zoo) or b.has(nan) or a in (oo, -oo) or b in (oo, -oo):
        raise ErrorDeEjercicio("Los límites deben ser números finitos válidos. Revisa el límite inferior y el superior.")
    paso("Antiderivada F:", rf"F({latex(v)}) = {latex(F)}")
    resultado = integrate(f, (v, a, b))
    paso("Evaluamos F(límite superior) − F(límite inferior):",
         rf"\left[{latex(F)}\right]_{{{latex(a)}}}^{{{latex(b)}}} = "
         rf"{latex(F.subs(v, b))} - \left({latex(F.subs(v, a))}\right) = {latex(resultado)}")
    if resultado.is_number and resultado.is_real and not resultado.is_Integer:
        paso("En decimales:", N(resultado, 10))

    if respuesta_indicada:
        try:
            candidata = leer(respuesta_indicada)
            diferencia = simplify(resultado - candidata)
            paso("Respuesta que aparece escrita en la fotografía:", candidata)
            if diferencia == 0:
                st.success("La respuesta impresa coincide con el cálculo. ✅")
            else:
                st.warning(
                    f"La respuesta impresa ({latex(candidata)}) no coincide. "
                    f"El resultado correcto según los límites reconocidos es {latex(resultado)}."
                )
        except ErrorDeEjercicio:
            st.info(f"La foto muestra una respuesta indicada ({respuesta_indicada}), pero no pude compararla automáticamente.")


# ---------- Cálculo: límites ----------
def tema_limites(texto, punto_txt, lado):
    f = leer(lado_derecho(texto))
    v = variable_de(f)
    a = leer(punto_txt)
    direccion = {"Ambos lados": "+-", "Izquierda": "-", "Derecha": "+"}[lado]
    if a in (oo, -oo):
        direccion = "+"
    sup = {"-": "^{-}", "+": "^{+}", "+-": ""}[direccion] if a not in (oo, -oo) else ""
    paso("Límite pedido:", rf"\lim_{{{latex(v)} \to {latex(a)}{sup}}} \left({latex(f)}\right)")

    try:
        directo = f.subs(v, a)
    except Exception:
        directo = nan
    if directo.is_finite is True:
        paso("1) Sustituimos directamente:", rf"f({latex(a)}) = {latex(directo)}")
        st.caption("Sale un número, así que ese es el valor del límite.")
    else:
        palabra = r"\text{indeterminación}" if directo == nan else r"\text{división entre cero}"
        paso("1) Intentamos sustituir directamente:", rf"f({latex(a)}) = {palabra}")
        st.caption("No se puede sustituir: hay que analizar el límite.")
        simple = simplify(f)
        if simple != f:
            paso("2) Simplificamos la expresión:", rf"{latex(f)} = {latex(simple)}")

    resultado = limit(f, v, a, direccion)
    if resultado == zoo and direccion == "+-":
        # Los dos lados no coinciden: el límite no existe
        izquierda = limit(f, v, a, "-")
        derecha = limit(f, v, a, "+")
        paso("Resultado: los límites laterales son distintos, así que el límite NO existe.",
             rf"\text{{por la izquierda: }} {latex(izquierda)} \qquad \text{{por la derecha: }} {latex(derecha)}")
        return
    paso("Resultado:", rf"\lim_{{{latex(v)} \to {latex(a)}{sup}}} \left({latex(f)}\right) = {latex(resultado)}")


# ---------- Trigonometría ----------
def tema_trigonometria(texto, accion, solo_vuelta):
    if accion == "Evaluar o simplificar":
        paso("Expresión:", leer(texto, evaluar=False))
        resultado = simplify(trigsimp(leer(texto)))
        if resultado.has(zoo) or resultado.has(nan):
            st.error("No está definido para ese ángulo.")
            return
        paso("Resultado exacto:", resultado)
        if resultado.is_number and not resultado.is_Integer:
            paso("En decimales:", N(resultado, 8))
        return

    izq, der = partir_ecuacion(texto)
    v = variable_de(izq - der)
    paso("Ecuación:", ecuacion_latex(izq, der))
    dominio = Interval.Ropen(0, 2 * pi) if solo_vuelta else S.Reals
    soluciones = solveset(Eq(izq, der), v, domain=dominio)
    paso("Soluciones" + (" entre 0 y 2π:" if solo_vuelta else " (n es un número entero):"),
         latex(soluciones))
    if isinstance(soluciones, FiniteSet):
        for valor in soluciones:
            grados = float(N(valor * 180 / pi, 10))
            st.latex(rf"{latex(v)} = {latex(valor)} \;\Rightarrow\; {fmt(grados)}^\circ")


# ---------- Estadística ----------
def leer_datos(texto):
    partes = [p for p in re.split(r"[,\s;]+", texto.strip()) if p]
    try:
        datos = [float(p) for p in partes]
    except ValueError:
        raise ErrorDeEjercicio("Escribe solo números separados por comas. Ejemplo: 4, 8, 15, 16")
    if not datos:
        raise ErrorDeEjercicio("Escribe tus datos separados por comas.")
    return datos


def tema_estadistica(texto):
    datos = leer_datos(texto)
    n = len(datos)
    ordenados = sorted(datos)
    suma = sum(datos)
    media = statistics.mean(datos)
    mediana = statistics.median(datos)
    moda = statistics.multimode(datos)

    paso("Datos ordenados:", ", ".join(fmt(d) for d in ordenados))
    paso("Media (promedio):",
         rf"\bar{{x}} = \frac{{\sum x_i}}{{n}} = \frac{{{fmt(suma)}}}{{{n}}} = {fmt(media)}")
    mitad = "el dato del centro" if n % 2 else "el promedio de los dos datos del centro"
    paso(f"Mediana: {mitad}", rf"\text{{Mediana}} = {fmt(mediana)}")
    if len(moda) == len(set(datos)) and n > 1:
        texto_moda = "No hay moda (ningún dato se repite)"
    else:
        texto_moda = ", ".join(fmt(m) for m in moda)

    filas = [
        ("Cantidad de datos (n)", str(n)),
        ("Suma", fmt(suma)),
        ("Media", fmt(media)),
        ("Mediana", fmt(mediana)),
        ("Moda", texto_moda),
        ("Mínimo", fmt(min(datos))),
        ("Máximo", fmt(max(datos))),
        ("Rango (máx − mín)", fmt(max(datos) - min(datos))),
        ("Varianza de población", fmt(statistics.pvariance(datos))),
        ("Desviación estándar de población", fmt(statistics.pstdev(datos))),
    ]
    if n >= 2:
        q1, _, q3 = statistics.quantiles(datos, n=4, method="inclusive")
        filas += [
            ("Varianza muestral", fmt(statistics.variance(datos))),
            ("Desviación estándar muestral", fmt(statistics.stdev(datos))),
            ("Cuartil 1 (Q1)", fmt(q1)),
            ("Cuartil 3 (Q3)", fmt(q3)),
            ("Rango intercuartílico", fmt(q3 - q1)),
        ]
    st.markdown("**Resumen:**")
    st.table(pd.DataFrame(filas, columns=["Medida", "Valor"]).set_index("Medida"))
    st.markdown("**Frecuencia de cada dato:**")
    st.bar_chart(pd.Series(datos).value_counts().sort_index())


# ---------- Geometría (usa casillas numéricas, sin escribir texto) ----------
FIGURAS = [
    "Cuadrado", "Rectángulo", "Triángulo (base y altura)", "Triángulo (tres lados)",
    "Círculo", "Trapecio", "Teorema de Pitágoras",
    "Cubo", "Caja (prisma rectangular)", "Cilindro", "Cono", "Esfera",
]


def resultado_geo(nombre, simbolo, formula, sustitucion, valor, aprox=False):
    exacto = abs(valor - round(valor)) < 1e-9
    igual = r"\approx" if aprox and not exacto else "="
    st.markdown(f"**{nombre}**")
    st.latex(rf"{simbolo} = {formula} = {sustitucion} {igual} {fmt(valor)}")


def tema_geometria():
    figura = st.selectbox("Figura o problema", FIGURAS, key="figura_geo")
    reconocidos = st.session_state.get("datos_geometria_foto") or {}
    if reconocidos:
        st.info("MateFácil rellenó las medidas que pudo reconocer en la fotografía. Compruébalas antes de calcular.")

    def num(etiqueta, valor=1.0, clave=None):
        clave = clave or "geo_" + re.sub(r"[^a-z0-9]+", "_", etiqueta.lower()).strip("_")
        if clave not in st.session_state:
            st.session_state[clave] = float(valor)
        return st.number_input(etiqueta, min_value=0.0, step=0.5, key=clave)

    if figura == "Cuadrado":
        l = num("Lado", 1.0, "geo_lado")
        resultado_geo("Área", "A", "l^2", rf"({fmt(l)})^2", l**2)
        resultado_geo("Perímetro", "P", "4l", rf"4({fmt(l)})", 4 * l)
    elif figura == "Rectángulo":
        b, h = num("Base", 1.0, "geo_base"), num("Altura", 1.0, "geo_altura")
        resultado_geo("Área", "A", r"b \cdot h", rf"{fmt(b)} \cdot {fmt(h)}", b * h)
        resultado_geo("Perímetro", "P", "2(b + h)", rf"2({fmt(b)} + {fmt(h)})", 2 * (b + h))
    elif figura == "Triángulo (base y altura)":
        b, h = num("Base", 1.0, "geo_base"), num("Altura", 1.0, "geo_altura")
        resultado_geo("Área", "A", r"\frac{b \cdot h}{2}", rf"\frac{{{fmt(b)} \cdot {fmt(h)}}}{{2}}", b * h / 2)
    elif figura == "Triángulo (tres lados)":
        a, b, c = num("Lado a", 3.0, "geo_lado_a"), num("Lado b", 4.0, "geo_lado_b"), num("Lado c", 5.0, "geo_lado_c")
        if a + b <= c or a + c <= b or b + c <= a:
            st.warning("Con esos lados no se puede formar un triángulo "
                       "(cada lado debe ser menor que la suma de los otros dos).")
        else:
            s = (a + b + c) / 2
            resultado_geo("Perímetro", "P", "a + b + c", rf"{fmt(a)} + {fmt(b)} + {fmt(c)}", a + b + c)
            resultado_geo("Semiperímetro", "s", r"\frac{a + b + c}{2}", rf"\frac{{{fmt(a + b + c)}}}{{2}}", s)
            area = math.sqrt(s * (s - a) * (s - b) * (s - c))
            resultado_geo("Área (fórmula de Herón)", "A", r"\sqrt{s(s-a)(s-b)(s-c)}",
                          rf"\sqrt{{{fmt(s)}({fmt(s - a)})({fmt(s - b)})({fmt(s - c)})}}", area, aprox=True)
    elif figura == "Círculo":
        r = num("Radio", 1.0, "geo_radio")
        resultado_geo("Área", "A", r"\pi r^2", rf"\pi ({fmt(r)})^2", math.pi * r**2, aprox=True)
        resultado_geo("Circunferencia (perímetro)", "P", r"2 \pi r", rf"2 \pi ({fmt(r)})", 2 * math.pi * r, aprox=True)
        resultado_geo("Diámetro", "d", "2r", rf"2({fmt(r)})", 2 * r)
    elif figura == "Trapecio":
        B, b, h = num("Base mayor", 6.0, "geo_base_mayor"), num("Base menor", 4.0, "geo_base_menor"), num("Altura", 3.0, "geo_altura")
        resultado_geo("Área", "A", r"\frac{(B + b) \cdot h}{2}",
                      rf"\frac{{({fmt(B)} + {fmt(b)}) \cdot {fmt(h)}}}{{2}}", (B + b) * h / 2)
    elif figura == "Teorema de Pitágoras":
        if "modo_pitagoras" not in st.session_state:
            st.session_state["modo_pitagoras"] = "La hipotenusa"
        modo = st.radio("¿Qué quieres hallar?", ["La hipotenusa", "Un cateto"], horizontal=True, key="modo_pitagoras")
        if modo == "La hipotenusa":
            a, b = num("Cateto a", 3.0, "geo_cateto_a"), num("Cateto b", 4.0, "geo_cateto_b")
            resultado_geo("Hipotenusa", "c", r"\sqrt{a^2 + b^2}",
                          rf"\sqrt{{({fmt(a)})^2 + ({fmt(b)})^2}}", math.sqrt(a * a + b * b), aprox=True)
        else:
            c, a = num("Hipotenusa c", 5.0, "geo_hipotenusa"), num("Cateto a", 3.0, "geo_cateto_a")
            if a >= c:
                st.warning("La hipotenusa debe ser mayor que el cateto.")
            else:
                resultado_geo("Cateto b", "b", r"\sqrt{c^2 - a^2}",
                              rf"\sqrt{{({fmt(c)})^2 - ({fmt(a)})^2}}", math.sqrt(c * c - a * a), aprox=True)
    elif figura == "Cubo":
        a = num("Arista", 1.0, "geo_arista")
        resultado_geo("Volumen", "V", "a^3", rf"({fmt(a)})^3", a**3)
        resultado_geo("Área total", "A", "6a^2", rf"6({fmt(a)})^2", 6 * a**2)
    elif figura == "Caja (prisma rectangular)":
        a, b, c = num("Largo", 1.0, "geo_largo"), num("Ancho", 1.0, "geo_ancho"), num("Alto", 1.0, "geo_altura")
        resultado_geo("Volumen", "V", r"l \cdot a \cdot h", rf"{fmt(a)} \cdot {fmt(b)} \cdot {fmt(c)}", a * b * c)
        resultado_geo("Área total", "A", "2(la + lh + ah)",
                      rf"2({fmt(a)}\cdot{fmt(b)} + {fmt(a)}\cdot{fmt(c)} + {fmt(b)}\cdot{fmt(c)})",
                      2 * (a * b + a * c + b * c))
    elif figura == "Cilindro":
        r, h = num("Radio", 1.0, "geo_radio"), num("Altura", 1.0, "geo_altura")
        resultado_geo("Volumen", "V", r"\pi r^2 h", rf"\pi ({fmt(r)})^2 ({fmt(h)})", math.pi * r**2 * h, aprox=True)
        resultado_geo("Área total", "A", r"2 \pi r (r + h)", rf"2 \pi ({fmt(r)})({fmt(r)} + {fmt(h)})",
                      2 * math.pi * r * (r + h), aprox=True)
    elif figura == "Cono":
        r, h = num("Radio", 1.0, "geo_radio"), num("Altura", 1.0, "geo_altura")
        g = math.sqrt(r * r + h * h)
        resultado_geo("Generatriz", "g", r"\sqrt{r^2 + h^2}", rf"\sqrt{{({fmt(r)})^2 + ({fmt(h)})^2}}", g, aprox=True)
        resultado_geo("Volumen", "V", r"\frac{\pi r^2 h}{3}", rf"\frac{{\pi ({fmt(r)})^2 ({fmt(h)})}}{{3}}",
                      math.pi * r**2 * h / 3, aprox=True)
        resultado_geo("Área total", "A", r"\pi r (r + g)", rf"\pi ({fmt(r)})({fmt(r)} + {fmt(g)})",
                      math.pi * r * (r + g), aprox=True)
    elif figura == "Esfera":
        r = num("Radio", 1.0, "geo_radio")
        resultado_geo("Volumen", "V", r"\frac{4}{3} \pi r^3", rf"\frac{{4}}{{3}} \pi ({fmt(r)})^3",
                      4 / 3 * math.pi * r**3, aprox=True)
        resultado_geo("Área", "A", r"4 \pi r^2", rf"4 \pi ({fmt(r)})^2", 4 * math.pi * r**2, aprox=True)

    st.caption("Las unidades son las que tú uses: si pones cm, el área sale en cm² y el volumen en cm³.")


def limpiar_contexto_foto():
    """Evita comparar una respuesta OCR antigua tras cambiar de tema o ejercicio."""
    st.session_state.pop("metadatos_foto", None)
    st.session_state.pop("resultado_indicado_foto", None)


def reiniciar_confirmacion_limites():
    """Obliga a revisar de nuevo los límites cuando el usuario modifica un campo."""
    st.session_state["confirmar_limites_integral"] = False


# ============================================================
#  6. LA PANTALLA (lo que se ve y se toca)
# ============================================================
st.title("🧮 MateFácil")
st.caption("Resuelve ejercicios paso a paso. Escribe el ejercicio o toma una foto para reconocerlo.")
tema = st.selectbox("Tema", TEMAS, key="tema", on_change=limpiar_contexto_foto)

# La lectura de fotos está disponible en todos los temas, incluida Geometría.
with st.expander("📷 Leer ejercicio desde una foto", expanded=False):
    st.caption("La foto se procesa en Gemini para reconocer la notación. Revisa siempre los datos antes de resolver.")
    origen = st.radio("Origen de la imagen", ["Galería", "Cámara"], horizontal=True, key="origen_foto")
    if origen == "Cámara":
        imagen = st.camera_input("Tomar fotografía", key="camara")
        if imagen is not None:
            st.session_state["galeria"] = None
    else:
        imagen = st.file_uploader("Seleccionar imagen", type=["png", "jpg", "jpeg", "webp"], key="galeria")
        if imagen is not None:
            st.session_state["camara"] = None
    if imagen is not None:
        st.image(imagen, width=360)
        st.button("🤖 Reconocer ejercicio", on_click=leer_foto, key="btn_leer_foto")
    aviso = st.session_state.get("aviso_foto")
    if aviso:
        nivel, mensaje = aviso
        getattr(st, nivel)(mensaje)

# Geometría tiene campos especializados, pero también recibe fotos para rellenarlos.
if tema == "Geometría":
    tema_geometria()
    st.stop()

# Opciones propias de cada tema.
op = {}
if tema == "Álgebra":
    op["accion"] = st.radio(
        "¿Qué quieres hacer?",
        ["Simplificar", "Factorizar", "Expandir", "Resolver ecuación", "Sistema de ecuaciones"],
        key="accion_algebra")
elif tema == "Funciones":
    op["valor"] = st.text_input("Evaluar f(x) en x = (opcional)", key="valor_funcion")
    op["xmin"], op["xmax"] = st.slider("Rango de la gráfica (eje x)", -50, 50, (-10, 10))
elif tema == "Derivadas":
    op["orden"] = st.radio("Orden de la derivada", [1, 2, 3], horizontal=True,
                           format_func=lambda n: {1: "Primera", 2: "Segunda", 3: "Tercera"}[n],
                           key="orden_derivada")
    op["punto"] = st.text_input("Evaluar la derivada en x = (opcional)", key="punto_derivada")
elif tema == "Integrales":
    st.caption("El límite inferior es el número que aparece DEBAJO de ∫; el superior es el que aparece ENCIMA. Si la foto no los reconoce con seguridad, los campos quedarán vacíos: no se inventan valores.")
    if "integral_definida" not in st.session_state:
        st.session_state["integral_definida"] = False
    op["definida"] = st.checkbox("Integral definida (con límites)", key="integral_definida")
    if op["definida"]:
        if "limite_inferior_integral" not in st.session_state:
            st.session_state["limite_inferior_integral"] = ""
        if "limite_superior_integral" not in st.session_state:
            st.session_state["limite_superior_integral"] = ""
        col1, col2 = st.columns(2)
        op["a"] = col1.text_input("Límite inferior (abajo)", key="limite_inferior_integral", on_change=reiniciar_confirmacion_limites)
        op["b"] = col2.text_input("Límite superior (arriba)", key="limite_superior_integral", on_change=reiniciar_confirmacion_limites)
        if "confirmar_limites_integral" not in st.session_state:
            st.session_state["confirmar_limites_integral"] = False
        st.warning("Antes de resolver, comprueba que el número de abajo y el de arriba coincidan exactamente con tu ejercicio. La IA puede confundirlos al leer la foto.")
        op["confirmados"] = st.checkbox("Confirmo que los límites de la integral son correctos", key="confirmar_limites_integral")
elif tema == "Cálculo (límites)":
    if "punto_limite" not in st.session_state:
        st.session_state["punto_limite"] = "0"
    op["punto"] = st.text_input("x tiende a (usa oo para infinito)", key="punto_limite")
    op["lado"] = st.radio("Acercándose desde", ["Ambos lados", "Izquierda", "Derecha"], horizontal=True, key="lado_limite")
elif tema == "Trigonometría":
    op["accion"] = st.radio("¿Qué quieres hacer?", ["Evaluar o simplificar", "Resolver ecuación"], horizontal=True, key="accion_trig")
    if op["accion"] == "Resolver ecuación":
        op["solo_vuelta"] = st.checkbox("Mostrar solo las soluciones entre 0 y 2π", value=True)

etiqueta = "Escribe tus datos (separados por comas)" if tema == "Estadística" else "Escribe tu ejercicio"
ejemplo = EJEMPLOS.get(tema, "")
if op.get("accion") == "Sistema de ecuaciones":
    ejemplo = "x + y = 5 ; x - y = 1"
elif op.get("accion") == "Resolver ecuación" and tema == "Trigonometría":
    ejemplo = "2sin(x) = 1"
elif op.get("accion") == "Resolver ecuación":
    ejemplo = "x^2 = 16"
ejercicio = st.text_input(etiqueta, key="ejercicio", placeholder=f"Ejemplo: {ejemplo}", on_change=limpiar_contexto_foto)

if st.button("Resolver", type="primary"):
    if not ejercicio.strip():
        st.warning("Escribe el ejercicio en la caja o léelo desde una fotografía.")
    else:
        metadata = st.session_state.get("metadatos_foto") or {}
        # Solo compara una respuesta de foto cuando pertenece al texto actualmente visible.
        respuesta_foto = ""
        if metadata and metadata.get("tema") == tema and ejercicio.strip() == str(metadata.get("expresion", "")).strip():
            respuesta_foto = str(metadata.get("resultado_indicado") or "").strip()
        try:
            if tema == "Aritmética":
                tema_aritmetica(ejercicio, respuesta_foto)
            elif tema == "Álgebra":
                tema_algebra(ejercicio, op["accion"])
            elif tema == "Ecuación lineal":
                tema_lineal(ejercicio)
            elif tema == "Ecuación cuadrática":
                tema_cuadratica(ejercicio)
            elif tema == "Funciones":
                tema_funciones(ejercicio, op["valor"], op["xmin"], op["xmax"])
            elif tema == "Derivadas":
                tema_derivadas(ejercicio, op["orden"], op["punto"])
            elif tema == "Integrales":
                tema_integrales(ejercicio, op["definida"], op.get("a", ""), op.get("b", ""), respuesta_foto, op.get("confirmados", False))
            elif tema == "Cálculo (límites)":
                tema_limites(ejercicio, op["punto"], op["lado"])
            elif tema == "Trigonometría":
                tema_trigonometria(ejercicio, op["accion"], op.get("solo_vuelta", False))
            elif tema == "Estadística":
                tema_estadistica(ejercicio)
        except ErrorDeEjercicio as error:
            st.error(str(error))
        except Exception as error:
            st.error("No pude resolver este ejercicio. Comprueba que la foto o la expresión estén completas.")
            with st.expander("Detalle técnico del error"):
                st.code(f"{type(error).__name__}: {error}")


