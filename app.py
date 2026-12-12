# ============================================================
#  MateFácil - App de matemáticas paso a paso
#  Python + Streamlit (la pantalla) + SymPy (las matemáticas)
#
#  Cómo se abre:   python -m streamlit run app.py
# ============================================================
import base64
import io
import math
import os
import re
import statistics

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image
from sympy import (
    E, Eq, FiniteSet, Integral, Interval, Poly, Symbol, N, diff, expand,
    factor, integrate, lambdify, latex, limit, nan, oo, pi, S, simplify,
    solve, solveset, sqrt, trigsimp, zoo,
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
MODELO_IA = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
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

# Instrucción que se le manda a la IA junto con la foto
INSTRUCCION_FOTO = (
    "Transcribe el ejercicio de matemáticas que aparece en la imagen en UNA "
    "sola línea de texto plano. Reglas: usa ^ para potencias, * para "
    "multiplicar, / para dividir, sqrt() para raíces, sin(), cos(), tan() "
    "para trigonometría y pi para π. Para ecuaciones usa el signo =. Si son "
    "datos de estadística, sepáralos con comas. Si hay varios ejercicios, "
    "transcribe solo el primero. No lo resuelvas ni agregues explicaciones: "
    "responde únicamente con el ejercicio."
)


# ============================================================
#  2. TRADUCTOR: de lo que escribe la persona a algo que SymPy entiende
# ============================================================
# Reglas extra: x^2 -> x**2   y   5x -> 5*x
REGLAS = standard_transformations + (
    convert_xor, implicit_multiplication_application,
)

# Símbolos "bonitos" que la gente (o la IA) puede escribir
SIMBOLOS = {
    "×": "*", "·": "*", "÷": "/", "−": "-", "–": "-",
    "²": "**2", "³": "**3", "π": "pi", "°": "*pi/180",
    "[": "(", "]": ")", "{": "(", "}": ")", "√": "sqrt",
}

# Nombres en español -> nombres que usa SymPy
NOMBRES_ES = {
    "sen": "sin", "tg": "tan", "ctg": "cot",
    "arcsen": "asin", "arccos": "acos", "arctan": "atan",
    "raiz": "sqrt", "raíz": "sqrt",
}

# Palabras largas que SÍ dejamos pasar (seguridad: nada más)
PALABRAS_PERMITIDAS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "asin", "acos", "atan",
    "sinh", "cosh", "tanh", "sqrt", "cbrt", "log", "exp", "abs", "pi",
    "factorial", "floor", "ceiling", "root", "binomial",
}


class ErrorDeEjercicio(Exception):
    """Error con un mensaje pensado para que lo lea la persona."""


def limpiar(texto):
    """Pone el texto en minúsculas y cambia símbolos y nombres en español."""
    t = texto.strip().lower()
    # "√9" o "√x" -> "sqrt(9)" / "sqrt(x)"
    t = re.sub(r"√\s*(\d+(\.\d+)?|[a-z])", r"sqrt(\1)", t)
    for viejo, nuevo in SIMBOLOS.items():
        t = t.replace(viejo, nuevo)
    for viejo, nuevo in NOMBRES_ES.items():
        t = re.sub(rf"(?<![a-z]){viejo}(?![a-z])", nuevo, t)
    return t


def leer(texto, evaluar=True):
    """Convierte un texto como '3x^2 + 1' en una expresión de SymPy."""
    t = limpiar(texto)
    # Gemini a veces antepone una palabra o frase al texto reconocido.
    t = re.sub(r"^\s*(?:write|answer|exercise|transcription|respuesta|ejercicio)\s*[:：-]?\s*", "", t)
    t = re.sub(r"^\s*(?:the\s+)?(?:integral|exercise)\s+(?:is|of)\s+", "", t)
    if len(t) > 200:
        raise ErrorDeEjercicio("El ejercicio es demasiado largo.")
    if "=" in t:
        raise ErrorDeEjercicio("Aquí no debe haber un signo =. "
                               "Para ecuaciones usa Ecuación lineal o cuadrática.")
    # Seguridad: solo números, letras y operadores matemáticos
    if not re.fullmatch(r"[0-9a-z\s+\-*/^().,!]*", t):
        raise ErrorDeEjercicio("Hay símbolos que no entiendo. "
                               "Usa números, letras y + - * / ^ ( )")
    for palabra in re.findall(r"[a-z]+", t):
        if len(palabra) > 3 and palabra not in PALABRAS_PERMITIDAS:
            raise ErrorDeEjercicio(f"No reconozco la palabra «{palabra}».")
    if not t.strip():
        raise ErrorDeEjercicio("Escribe el ejercicio en la caja de texto.")
    try:
        return parse_expr(t, local_dict={"e": E}, transformations=REGLAS,
                          evaluate=evaluar)
    except Exception as error:
        raise ErrorDeEjercicio(
            f"No entendí «{texto}». Revisa los paréntesis y los signos."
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


def pedir_a_la_ia(bytes_imagen):
    """Envía una imagen a Gemini y devuelve la transcripción del ejercicio."""
    clave = obtener_clave_gemini()
    if not clave:
        raise RuntimeError(
            "Falta configurar GEMINI_API_KEY. En Streamlit Cloud agrégala en "
            "App settings > Secrets; para probar localmente usa .streamlit/secrets.toml."
        )

    try:
        imagen = Image.open(io.BytesIO(bytes_imagen)).convert("RGB")
    except Exception as error:
        raise RuntimeError("No se pudo abrir la imagen. Usa JPG o PNG.") from error

    # Comprimir antes de enviarla: reduce transferencia y uso de memoria.
    imagen.thumbnail((1280, 1280))
    buffer = io.BytesIO()
    imagen.save(buffer, format="JPEG", quality=82, optimize=True)
    imagen_b64 = base64.b64encode(buffer.getvalue()).decode("ascii")

    instruccion = (
        "Actúa únicamente como lector de ejercicios matemáticos escritos a mano o impresos. "
        "Transcribe el ejercicio más destacado y devuelve SOLO su contenido matemático; "
        "no agregues frases, instrucciones, explicaciones, traducciones ni la palabra write. "
        "No resuelvas el ejercicio. Usa texto plano: potencias con ^, multiplicación con *, "
        "división con /, raíces como sqrt(...), y fracciones como (numerador)/(denominador). "
        "No uses LaTeX, Markdown, corchetes ni signos [?]. "
        "IMPORTANTE PARA INTEGRALES: conserva los límites si aparecen. Escribe una integral "
        "definida exactamente así: INTEGRAL[inferior=2;superior=1;funcion=x]. "
        "Si no tiene límites, escribe solo la función integranda, por ejemplo x^2+3x. "
        "Para derivadas, ecuaciones y demás ejercicios, conserva todos los números y signos. "
        "Si no puedes distinguir un dato, responde exactamente NO_RECONOCIDO."
    )
    payload = {
        "contents": [{
            "parts": [
                {"text": instruccion},
                {"inline_data": {"mime_type": "image/jpeg", "data": imagen_b64}},
            ]
        }],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 180},
    }

    try:
        respuesta = requests.post(
            URL_GEMINI,
            headers={"x-goog-api-key": clave},
            json=payload,
            timeout=(10, 90),
        )
    except requests.exceptions.Timeout as error:
        raise RuntimeError("La IA en la nube tardó demasiado. Intenta de nuevo con una foto más recortada.") from error
    except requests.exceptions.RequestException as error:
        raise RuntimeError(f"No se pudo conectar con la IA en la nube: {error}") from error

    if respuesta.status_code == 400:
        raise RuntimeError("Gemini rechazó la solicitud. Revisa que la imagen sea JPG/PNG y que el modelo esté disponible.")
    if respuesta.status_code in (401, 403):
        raise RuntimeError("La clave de Gemini no es válida o no tiene permiso. Revisa GEMINI_API_KEY en Secrets.")
    if respuesta.status_code == 429:
        raise RuntimeError("Se alcanzó el límite temporal de solicitudes de Gemini. Espera un momento y vuelve a intentar.")
    if respuesta.status_code != 200:
        raise RuntimeError(f"Error de Gemini (HTTP {respuesta.status_code}): {respuesta.text[:300]}")

    try:
        datos = respuesta.json()
        partes = datos["candidates"][0]["content"]["parts"]
        texto = " ".join(parte.get("text", "") for parte in partes).strip()
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise RuntimeError("Gemini respondió, pero no pude leer la transcripción. Intenta con otra foto.") from error

    texto = re.sub(r"^\s*```(?:text|python)?\s*|\s*```$", "", texto).strip()
    if not texto:
        raise RuntimeError("No pude reconocer el ejercicio. Intenta con una foto más clara y recortada.")
    return texto


def interpretar_integral_foto(texto):
    """Extrae los límites y la función si Gemini reconoce una integral definida."""
    patron = r"INTEGRAL\s*\[\s*inferior\s*=\s*([^;]+)\s*;\s*superior\s*=\s*([^;]+)\s*;\s*funcion\s*=\s*(.+?)\s*\]"
    coincidencia = re.fullmatch(patron, texto.strip(), flags=re.IGNORECASE)
    if not coincidencia:
        return texto.strip()
    inferior, superior, funcion = [parte.strip() for parte in coincidencia.groups()]
    st.session_state["foto_integral_definida"] = True
    st.session_state["foto_integral_inferior"] = inferior
    st.session_state["foto_integral_superior"] = superior
    return funcion


def leer_foto():
    """Lee la imagen elegida y rellena la caja de ejercicio."""
    imagen = st.session_state.get("camara")
    if imagen is None:
        imagen = st.session_state.get("galeria")

    if imagen is None:
        st.session_state["aviso_foto"] = ("warning", "Primero toma o selecciona una fotografía.")
        return

    try:
        with st.spinner("MateFácil está leyendo la imagen con IA en la nube..."):
            transcripcion = pedir_a_la_ia(imagen.getvalue())
        if transcripcion.strip().upper() == "NO_RECONOCIDO":
            raise RuntimeError("No pude distinguir el ejercicio. Intenta con una foto más cercana, derecha y bien iluminada.")
        transcripcion = interpretar_integral_foto(transcripcion)
        st.session_state["ejercicio"] = transcripcion
        st.session_state["aviso_foto"] = (
            "success",
            "Ejercicio reconocido. Revisa el texto y pulsa «Resolver» para obtener el procedimiento."
        )
    except Exception as error:
        st.session_state["aviso_foto"] = ("error", str(error))


# ============================================================
#  5. LOS TEMAS (cada uno es una función)
# ============================================================
# ---------- Aritmética ----------
def tema_aritmetica(texto):
    paso("Operación:", leer(texto, evaluar=False))
    resultado = leer(texto)
    if resultado.free_symbols:
        raise ErrorDeEjercicio("Hay letras en la operación. Para eso usa el tema Álgebra.")
    if resultado.has(zoo) or resultado.has(nan):
        st.error("No está definido: hay una división entre cero.")
        return
    paso("Resultado:", resultado)
    if not resultado.is_Integer:
        paso("En decimales:", N(resultado, 10))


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


def tema_integrales(texto, definida, limite_a, limite_b):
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
        paso("Resultado (la C es la constante de integración):", rf"{latex(F)} + C")
        return

    a, b = leer(limite_a), leer(limite_b)
    paso("Antiderivada F:", rf"F({latex(v)}) = {latex(F)}")
    resultado = integrate(f, (v, a, b))
    if a.has(oo) or b.has(oo) or a.has(-oo):
        paso("Resultado:", rf"\int_{{{latex(a)}}}^{{{latex(b)}}} {latex(f)} \, d{latex(v)} = {latex(resultado)}")
    else:
        paso("Evaluamos F(b) − F(a):",
             rf"\left[{latex(F)}\right]_{{{latex(a)}}}^{{{latex(b)}}} = "
             rf"{latex(F.subs(v, b))} - \left({latex(F.subs(v, a))}\right) = {latex(resultado)}")
    if resultado.is_number and resultado.is_real and not resultado.is_Integer:
        paso("En decimales:", N(resultado, 8))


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
    figura = st.selectbox("Figura o problema", FIGURAS)

    def num(etiqueta, valor=1.0):
        return st.number_input(etiqueta, min_value=0.0, value=valor, step=0.5)

    if figura == "Cuadrado":
        l = num("Lado")
        resultado_geo("Área", "A", "l^2", rf"({fmt(l)})^2", l**2)
        resultado_geo("Perímetro", "P", "4l", rf"4({fmt(l)})", 4 * l)
    elif figura == "Rectángulo":
        b, h = num("Base"), num("Altura")
        resultado_geo("Área", "A", r"b \cdot h", rf"{fmt(b)} \cdot {fmt(h)}", b * h)
        resultado_geo("Perímetro", "P", "2(b + h)", rf"2({fmt(b)} + {fmt(h)})", 2 * (b + h))
    elif figura == "Triángulo (base y altura)":
        b, h = num("Base"), num("Altura")
        resultado_geo("Área", "A", r"\frac{b \cdot h}{2}", rf"\frac{{{fmt(b)} \cdot {fmt(h)}}}{{2}}", b * h / 2)
    elif figura == "Triángulo (tres lados)":
        a, b, c = num("Lado a", 3.0), num("Lado b", 4.0), num("Lado c", 5.0)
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
        r = num("Radio")
        resultado_geo("Área", "A", r"\pi r^2", rf"\pi ({fmt(r)})^2", math.pi * r**2, aprox=True)
        resultado_geo("Circunferencia (perímetro)", "P", r"2 \pi r", rf"2 \pi ({fmt(r)})", 2 * math.pi * r, aprox=True)
        resultado_geo("Diámetro", "d", "2r", rf"2({fmt(r)})", 2 * r)
    elif figura == "Trapecio":
        B, b, h = num("Base mayor", 6.0), num("Base menor", 4.0), num("Altura", 3.0)
        resultado_geo("Área", "A", r"\frac{(B + b) \cdot h}{2}",
                      rf"\frac{{({fmt(B)} + {fmt(b)}) \cdot {fmt(h)}}}{{2}}", (B + b) * h / 2)
    elif figura == "Teorema de Pitágoras":
        modo = st.radio("¿Qué quieres hallar?", ["La hipotenusa", "Un cateto"], horizontal=True)
        if modo == "La hipotenusa":
            a, b = num("Cateto a", 3.0), num("Cateto b", 4.0)
            resultado_geo("Hipotenusa", "c", r"\sqrt{a^2 + b^2}",
                          rf"\sqrt{{({fmt(a)})^2 + ({fmt(b)})^2}}", math.sqrt(a * a + b * b), aprox=True)
        else:
            c, a = num("Hipotenusa c", 5.0), num("Cateto a", 3.0)
            if a >= c:
                st.warning("La hipotenusa debe ser mayor que el cateto.")
            else:
                resultado_geo("Cateto b", "b", r"\sqrt{c^2 - a^2}",
                              rf"\sqrt{{({fmt(c)})^2 - ({fmt(a)})^2}}", math.sqrt(c * c - a * a), aprox=True)
    elif figura == "Cubo":
        a = num("Arista")
        resultado_geo("Volumen", "V", "a^3", rf"({fmt(a)})^3", a**3)
        resultado_geo("Área total", "A", "6a^2", rf"6({fmt(a)})^2", 6 * a**2)
    elif figura == "Caja (prisma rectangular)":
        a, b, c = num("Largo"), num("Ancho"), num("Alto")
        resultado_geo("Volumen", "V", r"l \cdot a \cdot h", rf"{fmt(a)} \cdot {fmt(b)} \cdot {fmt(c)}", a * b * c)
        resultado_geo("Área total", "A", "2(la + lh + ah)",
                      rf"2({fmt(a)}\cdot{fmt(b)} + {fmt(a)}\cdot{fmt(c)} + {fmt(b)}\cdot{fmt(c)})",
                      2 * (a * b + a * c + b * c))
    elif figura == "Cilindro":
        r, h = num("Radio"), num("Altura")
        resultado_geo("Volumen", "V", r"\pi r^2 h", rf"\pi ({fmt(r)})^2 ({fmt(h)})", math.pi * r**2 * h, aprox=True)
        resultado_geo("Área total", "A", r"2 \pi r (r + h)", rf"2 \pi ({fmt(r)})({fmt(r)} + {fmt(h)})",
                      2 * math.pi * r * (r + h), aprox=True)
    elif figura == "Cono":
        r, h = num("Radio"), num("Altura")
        g = math.sqrt(r * r + h * h)
        resultado_geo("Generatriz", "g", r"\sqrt{r^2 + h^2}", rf"\sqrt{{({fmt(r)})^2 + ({fmt(h)})^2}}", g, aprox=True)
        resultado_geo("Volumen", "V", r"\frac{\pi r^2 h}{3}", rf"\frac{{\pi ({fmt(r)})^2 ({fmt(h)})}}{{3}}",
                      math.pi * r**2 * h / 3, aprox=True)
        resultado_geo("Área total", "A", r"\pi r (r + g)", rf"\pi ({fmt(r)})({fmt(r)} + {fmt(g)})",
                      math.pi * r * (r + g), aprox=True)
    elif figura == "Esfera":
        r = num("Radio")
        resultado_geo("Volumen", "V", r"\frac{4}{3} \pi r^3", rf"\frac{{4}}{{3}} \pi ({fmt(r)})^3",
                      4 / 3 * math.pi * r**3, aprox=True)
        resultado_geo("Área", "A", r"4 \pi r^2", rf"4 \pi ({fmt(r)})^2", 4 * math.pi * r**2, aprox=True)

    st.caption("Las unidades son las que tú uses: si pones cm, el área sale en cm² y el volumen en cm³.")


# ============================================================
#  6. LA PANTALLA (lo que se ve y se toca)
# ============================================================
st.title("🧮 MateFácil")
st.caption("Resuelve ejercicios de matemáticas paso a paso. Escríbelos o léelos desde una foto.")

tema = st.selectbox("Tema", TEMAS)

# Geometría usa casillas numéricas, así que tiene su propia pantalla
if tema == "Geometría":
    tema_geometria()
    st.stop()

# ---- Opciones propias de cada tema ----
op = {}
if tema == "Álgebra":
    op["accion"] = st.radio(
        "¿Qué quieres hacer?",
        ["Simplificar", "Factorizar", "Expandir", "Resolver ecuación", "Sistema de ecuaciones"])
elif tema == "Funciones":
    op["valor"] = st.text_input("Evaluar f(x) en x = (opcional)")
    op["xmin"], op["xmax"] = st.slider("Rango de la gráfica (eje x)", -50, 50, (-10, 10))
elif tema == "Derivadas":
    op["orden"] = st.radio("Orden de la derivada", [1, 2, 3], horizontal=True,
                           format_func=lambda n: {1: "Primera", 2: "Segunda", 3: "Tercera"}[n])
    op["punto"] = st.text_input("Evaluar la derivada en x = (opcional)")
elif tema == "Integrales":
    st.caption("Para una integral definida, activa la casilla y revisa los límites. El inferior es el de abajo y el superior es el de arriba.")
    definida_foto = bool(st.session_state.get("foto_integral_definida", False))
    op["definida"] = st.checkbox("Integral definida (con límites)", value=definida_foto)
    if op["definida"]:
        col1, col2 = st.columns(2)
        inferior_foto = st.session_state.get("foto_integral_inferior", "0")
        superior_foto = st.session_state.get("foto_integral_superior", "1")
        op["a"] = col1.text_input("Límite inferior", inferior_foto, key="limite_inferior_integral")
        op["b"] = col2.text_input("Límite superior", superior_foto, key="limite_superior_integral")
elif tema == "Cálculo (límites)":
    op["punto"] = st.text_input("x tiende a (usa oo para infinito)", "0")
    op["lado"] = st.radio("Acercándose desde", ["Ambos lados", "Izquierda", "Derecha"], horizontal=True)
elif tema == "Trigonometría":
    op["accion"] = st.radio("¿Qué quieres hacer?", ["Evaluar o simplificar", "Resolver ecuación"], horizontal=True)
    if op["accion"] == "Resolver ecuación":
        op["solo_vuelta"] = st.checkbox("Mostrar solo las soluciones entre 0 y 2π", value=True)

# ---- Caja de texto ----
etiqueta = "Escribe tus datos (separados por comas)" if tema == "Estadística" else "Escribe tu ejercicio"
ejemplo = EJEMPLOS.get(tema, "")
if op.get("accion") == "Sistema de ecuaciones":
    ejemplo = "x + y = 5 ; x - y = 1"
elif op.get("accion") == "Resolver ecuación" and tema == "Trigonometría":
    ejemplo = "2sin(x) = 1"
elif op.get("accion") == "Resolver ecuación":
    ejemplo = "x^2 = 16"
ejercicio = st.text_input(etiqueta, key="ejercicio", placeholder=f"Ejemplo: {ejemplo}")

# ---- Leer desde una foto ----
with st.expander("📷 Leer ejercicio desde una foto"):
    st.caption("La imagen se envía de forma segura desde el servidor a Gemini para reconocer el ejercicio. Necesita conexión a internet.")
    origen = st.radio(
        "Origen de la imagen",
        ["Galería", "Cámara"],
        horizontal=True,
        key="origen_foto",
    )
    if origen == "Cámara":
        imagen = st.camera_input("Tomar fotografía", key="camara")
        if imagen is not None:
            st.session_state["galeria"] = None
    else:
        imagen = st.file_uploader(
            "Seleccionar imagen",
            type=["png", "jpg", "jpeg"],
            key="galeria",
        )
        if imagen is not None:
            st.session_state["camara"] = None

    if imagen is not None:
        st.image(imagen, width=320)
        st.button("🤖 Reconocer ejercicio", on_click=leer_foto, key="btn_leer_foto")

    aviso = st.session_state.get("aviso_foto")
    if aviso:
        nivel, mensaje = aviso
        getattr(st, nivel)(mensaje)

# ---- Botón Resolver ----
if st.button("Resolver", type="primary"):
    if not ejercicio.strip():
        st.warning("Escribe el ejercicio en la caja de texto (o léelo desde una foto).")
    else:
        try:
            if tema == "Aritmética":
                tema_aritmetica(ejercicio)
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
                tema_integrales(ejercicio, op["definida"], op.get("a", "0"), op.get("b", "1"))
            elif tema == "Cálculo (límites)":
                tema_limites(ejercicio, op["punto"], op["lado"])
            elif tema == "Trigonometría":
                tema_trigonometria(ejercicio, op["accion"], op.get("solo_vuelta", False))
            elif tema == "Estadística":
                tema_estadistica(ejercicio)
        except ErrorDeEjercicio as error:
            st.error(str(error))
        except Exception as error:
            st.error(f"No pude resolver este ejercicio. Revisa cómo está escrito (ejemplo: {ejemplo}).")
            with st.expander("Detalle técnico del error"):
                st.code(f"{type(error).__name__}: {error}")
