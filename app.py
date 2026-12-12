# MateFácil  -  se abre con:  python -m streamlit run app.py
import base64, io, json, math, os, re, statistics, unicodedata

import numpy as np
import pandas as pd
import requests
import streamlit as st
import sympy as sp
from PIL import Image, ImageOps
from sympy.calculus.util import continuous_domain
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr,
    standard_transformations)

st.set_page_config(page_title="MateFácil", page_icon="🧮")
L = sp.latex

EJEMPLOS = {
    "Aritmética": "3/4 + 2/5*(6-1)", "Álgebra": "x^2 - 9  (o  x+y=5; x-y=1)",
    "Ecuación lineal": "2x + 3 = 11", "Ecuación cuadrática": "x^2 - 5x + 6 = 0",
    "Funciones": "x^2 - 4", "Derivadas": "x^3 + 2x", "Integrales": "3x^2 + 2x",
    "Cálculo (límites)": "senx/x", "Trigonometría": "sen(30°) + cos(60°)",
    "Geometría": "", "Estadística": "4, 8, 15, 16, 23, 42",
}
TEMAS = list(EJEMPLOS)


class ErrorMate(Exception):
    pass


# ---------------- LECTOR DE EXPRESIONES ----------------
REGLAS = standard_transformations + (convert_xor, implicit_multiplication_application)
FUNCS = {n: getattr(sp, n) for n in
         "sin cos tan cot sec csc asin acos atan sinh cosh tanh sqrt cbrt log exp factorial".split()}
FUNCS.update(abs=sp.Abs, pi=sp.pi, e=sp.E, oo=sp.oo, i=sp.I)
ES = {"sen": "sin", "asen": "asin", "arcsen": "asin", "arcsin": "asin", "arccos": "acos",
      "arctan": "atan", "atg": "atan", "tg": "tan", "ctg": "cot", "cotg": "cot",
      "cosec": "csc", "ln": "log", "raiz": "sqrt"}
PATRON = re.compile("|".join(sorted([*FUNCS, *ES, "theta", "alpha", "beta"],
                                    key=len, reverse=True)) + "|[a-z]")
SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿˣ", "0123456789+-()nx")


def limpiar(t):
    """Convierte símbolos Unicode, LaTeX y escritura en español."""
    t = str(t).replace("º", "°")
    t = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿˣ]+", lambda m: "^(" + m[0].translate(SUPER) + ")", t)
    t = re.sub(r"[¼½¾⅓⅔⅕⅛]", lambda m: "(" + unicodedata.normalize("NFKC", m[0]) + ")", t)
    t = unicodedata.normalize("NFKC", t).replace("⁄", "/").lower().replace("raíz", "raiz")
    t = t.replace("$", "").replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac")
    g = r"\{((?:[^{}]|\{[^{}]*\})*)\}"
    anterior = None
    while anterior != t:
        anterior = t
        t = re.sub(r"\\frac\s*" + g + r"\s*" + g, r"((\1)/(\2))", t)
    t = re.sub(r"\\sqrt\s*\[(\w+)\]\s*" + g, r"((\2)^(1/\1))", t)
    for a, b in (("\\cdot", "*"), ("\\times", "*"), ("\\div", "/"), ("\\infty", "oo"),
                 ("\\,", " "), ("\\;", " "), ("\\mathrm", ""), ("\\operatorname", "")):
        t = t.replace(a, b)
    t = re.sub(r"\\([a-z]+)", r" \1 ", t).replace("{", "(").replace("}", ")")
    t = re.sub(r"(?<![a-z])(sin|sen|cos|tan|tg)\s*\^\s*\(?\s*-\s*1\s*\)?", r"a\1", t)
    t = re.sub(r"∛\s*(\d+|[a-z])", r"cbrt(\1)", t)
    t = re.sub(r"√\s*(\d+(?:\.\d+)?|π|[a-z](?![a-z])(?:\^\(\d+\))?)", r"sqrt(\1)", t)
    for a, b in zip("×·⋅÷−–[]", "***/--()"):
        t = t.replace(a, b)
    for a, b in (("√", "sqrt"), ("∛", "cbrt"), ("π", " pi "), ("∞", "oo"), ("°", "*pi/180")):
        t = t.replace(a, b)
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", t)
    return re.sub(r"\|([^|]+)\|", r"abs(\1)", t).strip()


def separar(m):  # "xsenx" -> "x sin x"
    partes = PATRON.findall(m[0])
    if sum(len(p) == 1 for p in partes) > 4:
        raise ErrorMate(f"No reconozco «{m[0]}».")
    return " ".join(ES.get(p, p) for p in partes)


def leer(texto, evaluar=True):
    t = limpiar(texto)
    raros = set(re.findall(r"[^0-9a-z\s+\-*/^().,!]", t))
    if not t or len(t) > 400:
        raise ErrorMate("Falta la expresión o es demasiado larga.")
    if raros:
        raise ErrorMate("Símbolos no reconocidos: " + " ".join(raros))
    t = re.sub(r"(\d)(?=[a-z])", r"\1 ", re.sub("[a-z]+", separar, t))
    nombres = {n: sp.Symbol(n) for n in re.findall("[a-z]+", t)}
    try:
        return parse_expr(t, local_dict={**nombres, **FUNCS}, transformations=REGLAS, evaluate=evaluar)
    except Exception:
        raise ErrorMate(f"No entendí «{texto}». Revisa paréntesis y signos.")


def lados(t):
    p = t.split("=")
    if len(p) != 2:
        raise ErrorMate("Escribe una ecuación con un solo signo =.")
    return leer(p[0]), leer(p[1])


def quitar(t):  # quita "lim x->0", "f(x)=" y "d/dx"
    t = re.sub(r"^\s*l[ií]m(?:ite)?[_\s]*\(?\s*[a-z]\s*(?:→|->)\s*[^\s)]+\)?", "", t, flags=re.I)
    return re.sub(r"^\s*d\s*/\s*d[a-z]\s*", "", t.split("=")[-1], flags=re.I)


# ---------------- AYUDAS ----------------
def variable(f):
    libres = sorted(f.free_symbols, key=str)
    x = sp.Symbol("x")
    return x if x in libres or not libres else libres[0]


def ver(titulo, tex=None):
    st.markdown(f"**{titulo}**")
    if tex is not None:
        st.latex(tex if isinstance(tex, str) else L(tex))


def aprox(x):
    return rf" \approx {L(sp.N(x, 8))}" if x.is_number and not x.is_Integer else ""


def comparar(resultado, escrito):
    if escrito.strip():
        if sp.simplify(resultado - leer(escrito)) == 0:
            st.success("La respuesta escrita es correcta ✅")
        else:
            st.warning("La respuesta escrita no coincide.")


# ---------------- TEMAS ----------------
def aritmetica(t, escrito):
    if "=" in t:
        t, escrito = t.split("=", 1)
    r = sp.simplify(leer(t))
    if r.free_symbols:
        raise ErrorMate("Hay letras: usa el tema Álgebra.")
    if r.has(sp.zoo, sp.nan):
        raise ErrorMate("No está definida (división entre cero).")
    ver("Operación:", leer(t, False))
    ver("Resultado:", L(r) + aprox(r))
    comparar(r, escrito)


def ecuacion(t):
    izq, der = lados(t)
    f = sp.expand(izq - der)
    v = variable(f)
    ver("Ecuación:", f"{L(izq)} = {L(der)}")
    ver("Igualamos a cero:", f"{L(f)} = 0")
    if f == 0:
        return st.info("Tiene infinitas soluciones.")
    p = f.as_poly(v)
    if p is not None and p.degree() == 1:
        a, b = p.all_coeffs()
        ver("Pasamos el término independiente:", f"{L(a * v)} = {L(-b)}")
        ver("Dividimos entre el coeficiente:", f"{L(v)} = {L(-b / a)}")
    elif p is not None and p.degree() == 2:
        a, b, c = p.all_coeffs()
        ver("Coeficientes:", rf"a={L(a)},\quad b={L(b)},\quad c={L(c)}")
        ver("Discriminante:", rf"\Delta = b^2-4ac = {L(b**2 - 4*a*c)}")
        ver("Fórmula general:", r"x=\frac{-b\pm\sqrt{\Delta}}{2a}")
    soluciones = sp.solve(f, v)
    if not soluciones:
        return st.warning("No tiene solución.")
    ver("Soluciones:")
    for s in soluciones:
        st.latex(f"{L(v)} = {L(s)}" + aprox(s))


def algebra(t, accion):
    if ";" in t:
        ecs = [lados(x) for x in t.split(";") if x.strip()]
        ver("Sistema:")
        for i, d in ecs:
            st.latex(f"{L(i)} = {L(d)}")
        soluciones = sp.solve([i - d for i, d in ecs], dict=True)
        if not soluciones:
            return st.warning("El sistema no tiene solución.")
        ver("Solución:")
        for s in soluciones:
            for letra, valor in s.items():
                st.latex(f"{L(letra)} = {L(valor)}")
    elif "=" in t:
        ecuacion(t)
    else:
        operar = {"Factorizar": sp.factor, "Expandir": sp.expand}.get(accion, sp.simplify)
        ver("Expresión:", leer(t, False))
        ver(f"{accion}:", operar(leer(t)))


def funciones(t, punto, rango):
    f = leer(quitar(t))
    v = variable(f)
    ver("Función:", f"f({v}) = {L(f)}")
    try:
        ver("Dominio:", continuous_domain(f, v, sp.S.Reals))
        ver("Cortes con el eje x:", sp.solveset(f, v, sp.S.Reals))
    except Exception:
        st.caption("No pude calcular todo el análisis de esta función.")
    if f.subs(v, 0).is_finite:
        ver("Corte con el eje y:", f.subs(v, 0))
    if punto.strip():
        p = leer(punto)
        ver("Evaluación:", f"f({L(p)}) = {L(f.subs(v, p))}")
    try:
        x = np.linspace(*rango, 400)
        with np.errstate(all="ignore"):
            y = np.asarray(sp.lambdify(v, f, "numpy")(x), dtype=float) * np.ones_like(x)
        y[~np.isfinite(y)] = np.nan
        st.line_chart(pd.DataFrame({"f": y}, index=x))
    except Exception:
        st.caption("No pude dibujar la gráfica.")


def derivadas(t, orden, punto):
    f = leer(quitar(t))
    v = variable(f)
    ver("Función:", f"f({v}) = {L(f)}")
    g = f
    for n in range(1, orden + 1):
        if g.is_Add:
            st.caption("Derivamos término por término:")
            for term in g.args:
                st.latex(rf"\frac{{d}}{{d{v}}}\left({L(term)}\right) = {L(sp.diff(term, v))}")
        elif g.is_Mul:
            st.caption("Regla del producto, del cociente o constante por función.")
        else:
            st.caption("Regla de la potencia, derivada básica o regla de la cadena.")
        g = sp.simplify(sp.diff(g, v))
        nombre = "f" + "'" * n
        ver(f"Derivada {n}:", f"{nombre}({v}) = {L(g)}")
    if punto.strip():
        p = leer(punto)
        ver("Evaluación:", f"{nombre}({L(p)}) = {L(g.subs(v, p))}")


def integrales(t, a, b, escrito):
    t = re.sub(r"[₀-₉]+", lambda m: "_(" + unicodedata.normalize("NFKC", m[0]) + ")", t)
    t = limpiar(t)
    m = re.match(r"\s*(?:∫|int(?![a-z]))\s*(?:_\s*(\([^()]*\)|-?\w+)\s*\^\s*(\([^()]*\)|-?\w+))?", t)
    if m:  # permite escribir ∫_0^1 x^2 dx
        t = t[m.end():]
        if m[1]:
            a, b = m[1], m[2]
    if "=" in t:
        izq, der = t.split("=", 1)
        if re.fullmatch(r"\s*(y|[a-z]\s*\(\s*[a-z]\s*\))\s*", izq):
            t = der
        else:
            t, escrito = izq, der
    var = None
    d = re.search(r"\*?\s*\(?d\)?\s*([a-z])\s*$", t)
    if d:
        var, t = d[1], t[:d.start()]
    n = re.match(r"[\s(]*d([a-z])\)?\s*/", t)  # dx/(...)
    if n:
        var, t = n[1], t[:n.start(1) - 1] + "1" + t[n.end(1):]
    f = leer(t.strip() or "1")
    v = sp.Symbol(var) if var else variable(f)
    ver("Integral:", rf"\int \left({L(f)}\right) d{v}")
    F = sp.integrate(f, v)
    exacta = not F.has(sp.Integral)
    if exacta:
        for term in sp.Add.make_args(f):
            st.latex(rf"\int {L(term)}\,d{v} = {L(sp.integrate(term, v))}")

    if not a.strip() and not b.strip():
        if not exacta:
            raise ErrorMate("No encontré una antiderivada para esta función.")
        ver("Resultado:", f"{L(F)} + C")
        if escrito.strip():
            comparar(sp.diff(leer(escrito), v), str(f))
        return
    if not a.strip() or not b.strip():
        raise ErrorMate("Falta un límite (abajo o arriba).")
    a, b = leer(a), leer(b)
    r = sp.integrate(f, (v, a, b))
    if r.has(sp.Integral):
        r = sp.N(r)
        st.caption("Valor aproximado (no hay forma exacta sencilla).")
    if r.has(sp.oo, -sp.oo, sp.zoo, sp.nan):
        return st.warning("La integral diverge.")
    if exacta:
        ver("Antiderivada F(x):", F)
        st.caption("Se calcula F(límite de arriba) − F(límite de abajo).")
    ver("Resultado:", rf"\int_{{{L(a)}}}^{{{L(b)}}} {L(f)}\,d{v} = {L(r)}" + aprox(r))
    comparar(r, escrito)


def limites(t, punto, lado):
    m = re.search(r"(?:→|->)\s*([^\s)]+)", t)
    if m:
        punto = m[1]
    f = leer(quitar(t))
    v = variable(f)
    a = leer(punto)
    ver("Límite:", rf"\lim_{{{v} \to {L(a)}}} \left({L(f)}\right)")
    directo = f.subs(v, a)
    if directo.is_finite:
        ver("Sustitución directa:", directo)
    else:
        st.caption("No se puede sustituir directamente; se analiza el límite.")
        if sp.simplify(f) != f:
            ver("Simplificamos:", sp.simplify(f))
    if a in (sp.oo, -sp.oo):
        r = sp.limit(f, v, a)
    elif lado != "Ambos lados":
        r = sp.limit(f, v, a, "-" if lado == "Izquierda" else "+")
    else:
        izq, r = sp.limit(f, v, a, "-"), sp.limit(f, v, a, "+")
        if izq != r:
            return ver("No existe: los límites laterales son distintos.", rf"{L(izq)} \neq {L(r)}")
    ver("Resultado:", r)


def trigonometria(t):
    if "=" not in t:
        r = sp.simplify(sp.trigsimp(leer(t)))
        if r.has(sp.zoo, sp.nan):
            raise ErrorMate("No está definido para ese ángulo.")
        ver("Expresión:", leer(t, False))
        return ver("Resultado:", L(r) + aprox(r))
    izq, der = lados(t)
    v = variable(izq - der)
    s = sp.solveset(izq - der, v, sp.Interval.Ropen(0, 2 * sp.pi))
    ver("Ecuación:", f"{L(izq)} = {L(der)}")
    ver("Soluciones entre 0 y 2π:", s)
    if isinstance(s, sp.FiniteSet):
        for x in s:
            st.latex(rf"{L(x)} = {float(x * 180 / sp.pi):g}^\circ")


def estadistica(t):
    try:
        d = [float(x) for x in re.split(r"[,\s;]+", t.strip()) if x]
    except ValueError:
        raise ErrorMate("Escribe solo números separados por comas.")
    if not d:
        raise ErrorMate("Faltan los datos.")
    filas = {"Cantidad": len(d), "Suma": sum(d), "Media": statistics.mean(d),
             "Mediana": statistics.median(d), "Mínimo": min(d), "Máximo": max(d),
             "Rango": max(d) - min(d), "Varianza (población)": statistics.pvariance(d),
             "Desviación (población)": statistics.pstdev(d)}
    if len(d) > 1:
        q1, _, q3 = statistics.quantiles(d, n=4, method="inclusive")
        filas.update({"Desviación (muestra)": statistics.stdev(d), "Q1": q1, "Q3": q3})
    st.table(pd.DataFrame({"Valor": [f"{x:.10g}" for x in filas.values()]}, index=list(filas)))
    moda = statistics.multimode(d)
    sin_moda = len(d) > 1 and len(moda) == len(set(d))
    st.markdown("**Moda:** " + ("no hay" if sin_moda else ", ".join(f"{x:g}" for x in moda)))
    st.bar_chart(pd.Series(d).value_counts().sort_index())


# ---------------- GEOMETRÍA ----------------
def heron(a, b, c):
    if 2 * max(a, b, c) >= a + b + c:
        raise ValueError
    s = (a + b + c) / 2
    return {"Perímetro": a + b + c, "Área (Herón)": math.sqrt(s * (s-a) * (s-b) * (s-c))}


P = math.pi
FIGURAS = {
    "Cuadrado": ("lado", lambda l: {"Área = l²": l*l, "Perímetro = 4l": 4*l}),
    "Rectángulo": ("base altura", lambda b, h: {"Área = b·h": b*h, "Perímetro = 2(b+h)": 2*(b+h)}),
    "Triángulo": ("base altura", lambda b, h: {"Área = b·h/2": b*h/2}),
    "Triángulo (tres lados)": ("lado_a lado_b lado_c", heron),
    "Círculo": ("radio", lambda r: {"Área = πr²": P*r*r, "Circunferencia = 2πr": 2*P*r}),
    "Trapecio": ("base_mayor base_menor altura", lambda B, b, h: {"Área = (B+b)h/2": (B+b)*h/2}),
    "Pitágoras (hipotenusa)": ("cateto_a cateto_b", lambda a, b: {"c = √(a²+b²)": math.hypot(a, b)}),
    "Pitágoras (cateto)": ("hipotenusa cateto_a", lambda c, a: {"b = √(c²−a²)": math.sqrt(c*c - a*a)}),
    "Cubo": ("arista", lambda a: {"Volumen = a³": a**3, "Área = 6a²": 6*a*a}),
    "Caja": ("largo ancho altura", lambda a, b, c: {"Volumen": a*b*c, "Área total": 2*(a*b+a*c+b*c)}),
    "Cilindro": ("radio altura", lambda r, h: {"Volumen = πr²h": P*r*r*h, "Área total": 2*P*r*(r+h)}),
    "Cono": ("radio altura", lambda r, h: {"Volumen = πr²h/3": P*r*r*h/3,
                                           "Área total": P*r*(r + math.hypot(r, h))}),
    "Esfera": ("radio", lambda r: {"Volumen = 4πr³/3": 4*P*r**3/3, "Área = 4πr²": 4*P*r*r}),
}


# ---------------- LECTURA DE FOTOS ----------------
INSTRUCCION = f"""Eres un transcriptor experto de matemáticas impresas o a mano. No resuelvas.
Lee el primer ejercicio completo y devuelve SOLO un JSON. Primero copia en "transcripcion"
todo el ejercicio símbolo por símbolo y luego llena el resto:
{{"transcripcion":"","tema":"","expresion":"","accion":"","orden":1,"punto":"",
"lado":"Ambos lados","limite_inferior":"","limite_superior":"","resultado":"",
"figura":"","medidas":{{}},"duda":""}}
tema: una de {TEMAS}.
expresion, punto y límites en texto plano, sin LaTeX: x^2, (a)/(b), sqrt(x), abs(x), exp(x),
ln(x), log(x, 10), sin(x)^2, asin(x), pi, oo. Agrupa con paréntesis.
Integrales: solo el integrando seguido de dx (o la variable que sea); limite_inferior es el
número DEBAJO del signo integral y limite_superior el de ARRIBA; vacíos si no hay.
Derivadas: solo la función; orden 1, 2 o 3. Límites: solo la función; punto es a dónde tiende x.
Funciones: lo que sigue a f(x)=. Ecuaciones: ambos lados con =; sistemas separados por ;.
Estadística: números separados por comas. accion: Simplificar, Factorizar o Expandir.
Geometría: figura, una de {list(FIGURAS)}; medidas numéricas con claves lado, base, altura,
radio, base_mayor, base_menor, lado_a, lado_b, lado_c, cateto_a, cateto_b, hipotenusa,
largo, ancho, arista. Una respuesta ya escrita va en resultado.
No inventes nada: lo que no se vea déjalo vacío y explícalo en duda."""


def config(nombre, defecto=""):
    try:
        valor = st.secrets.get(nombre, "")
    except Exception:
        valor = ""
    return valor or os.getenv(nombre, defecto)


def sin_acentos(t):
    return unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()


def leer_foto(datos):
    s = st.session_state
    try:
        if not config("GEMINI_API_KEY"):
            raise ErrorMate("Falta GEMINI_API_KEY en Secrets.")
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(datos))).convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
        if max(img.size) < 1000:
            k = 1000 / max(img.size)
            img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
        img.thumbnail((2200, 2200))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=95)
        cuerpo = {
            "contents": [{"parts": [
                {"text": INSTRUCCION},
                {"inline_data": {"mime_type": "image/jpeg",
                                 "data": base64.b64encode(buf.getvalue()).decode()}}]}],
            "generationConfig": {"maxOutputTokens": 8192, "responseMimeType": "application/json"},
        }
        modelo = config("GEMINI_MODEL", "gemini-3.8-flash")
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{modelo}:generateContent",
            headers={"x-goog-api-key": config("GEMINI_API_KEY")}, json=cuerpo, timeout=(15, 120))
        if resp.status_code != 200:
            raise ErrorMate(f"Error de Gemini {resp.status_code}: {resp.text[:200]}")
        partes = resp.json()["candidates"][0]["content"]["parts"]
        texto = "".join(p.get("text", "") for p in partes)
        r = json.loads(re.sub(r"^\s*```(?:json)?|```\s*$", "", texto).strip())
        r = r[0] if isinstance(r, list) else r

        def campo(k):
            return "" if r.get(k) is None else str(r[k]).strip()

        tema = next((t for t in TEMAS if sin_acentos(t) == sin_acentos(campo("tema"))), None)
        if not tema:
            raise ErrorMate("No pude identificar el tipo de ejercicio.")
        s.tema, s.ejercicio, s.escrito = tema, campo("expresion"), campo("resultado")
        s.punto, s.a, s.b = campo("punto"), campo("limite_inferior"), campo("limite_superior")
        s.orden = int(campo("orden")) if campo("orden") in ("1", "2", "3") else 1
        if campo("lado") in ("Ambos lados", "Izquierda", "Derecha"):
            s.lado = campo("lado")
        if campo("accion") in ("Simplificar", "Factorizar", "Expandir"):
            s.accion = campo("accion")
        if campo("figura") in FIGURAS:
            s.figura = campo("figura")
        for k, v in (r.get("medidas") or {}).items():
            try:
                s["geo_" + k] = abs(float(v))
            except (TypeError, ValueError):
                pass
        s.aviso = ("warning" if campo("duda") else "success",
                   f"Leí: `{campo('transcripcion')}`. Revisa los datos. {campo('duda')}")
    except ErrorMate as error:
        s.aviso = ("error", str(error))
    except Exception as error:
        s.aviso = ("error", f"No pude leer la foto ({type(error).__name__}). Intenta otra vez.")


# ---------------- PANTALLA ----------------
s = st.session_state
for clave in ("ejercicio", "punto", "a", "b", "escrito"):
    s.setdefault(clave, "")


def olvidar():
    s.escrito = ""


st.title("🧮 MateFácil")
tema = st.selectbox("Tema", TEMAS, key="tema", on_change=olvidar)

with st.expander("📷 Leer ejercicio desde una foto"):
    if st.checkbox("Usar la cámara"):
        foto = st.camera_input("Tomar foto")
    else:
        foto = st.file_uploader("Elegir imagen", type=["png", "jpg", "jpeg", "webp"])
    if foto:
        st.image(foto, width=360)
        st.button("🤖 Reconocer ejercicio", on_click=leer_foto, args=(foto.getvalue(),))
    if "aviso" in s:
        getattr(st, s.aviso[0])(s.aviso[1])

if tema == "Geometría":
    figura = st.selectbox("Figura", list(FIGURAS), key="figura")
    nombres, calcular = FIGURAS[figura]
    medidas = []
    for nombre in nombres.split():
        s.setdefault("geo_" + nombre, 1.0)
        medidas.append(st.number_input(nombre.replace("_", " ").capitalize(),
                                       min_value=0.0, key="geo_" + nombre))
    try:
        for etiqueta, valor in calcular(*medidas).items():
            st.markdown(f"**{etiqueta}** → {valor:.10g}")
    except ValueError:
        st.warning("Con esas medidas no se puede formar la figura.")
    st.stop()

if tema == "Álgebra":
    accion = st.radio("¿Qué quieres hacer?", ["Simplificar", "Factorizar", "Expandir"],
                      horizontal=True, key="accion")
texto = st.text_input("Datos" if tema == "Estadística" else "Escribe tu ejercicio",
                      key="ejercicio", placeholder="Ejemplo: " + EJEMPLOS[tema], on_change=olvidar)
if tema == "Integrales":
    c1, c2 = st.columns(2)
    c1.text_input("Límite inferior (abajo)", key="a")
    c2.text_input("Límite superior (arriba)", key="b")
    st.caption("Déjalos vacíos si la integral no tiene límites. Revísalos si vienen de una foto.")
if tema in ("Funciones", "Derivadas"):
    st.text_input("Evaluar en x = (opcional)", key="punto")
if tema == "Funciones":
    rango = st.slider("Rango de la gráfica", -50, 50, (-10, 10))
if tema == "Derivadas":
    orden = st.radio("Orden", [1, 2, 3], horizontal=True, key="orden")
if tema == "Cálculo (límites)":
    st.text_input("x tiende a (oo = infinito)", key="punto")
    lado = st.radio("Desde", ["Ambos lados", "Izquierda", "Derecha"], horizontal=True, key="lado")

if st.button("Resolver", type="primary"):
    resolver = {
        "Aritmética": lambda: aritmetica(texto, s.escrito),
        "Álgebra": lambda: algebra(texto, accion),
        "Ecuación lineal": lambda: ecuacion(texto),
        "Ecuación cuadrática": lambda: ecuacion(texto),
        "Funciones": lambda: funciones(texto, s.punto, rango),
        "Derivadas": lambda: derivadas(texto, orden, s.punto),
        "Integrales": lambda: integrales(texto, s.a, s.b, s.escrito),
        "Cálculo (límites)": lambda: limites(texto, s.punto, lado),
        "Trigonometría": lambda: trigonometria(texto),
        "Estadística": lambda: estadistica(texto),
    }
    try:
        if not texto.strip():
            raise ErrorMate("Escribe el ejercicio o léelo desde una foto.")
        resolver[tema]()
    except ErrorMate as error:
        st.error(str(error))
    except Exception as error:
        st.error(f"No pude resolverlo. Detalle: {type(error).__name__}: {error}")
