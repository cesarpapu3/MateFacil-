import glob
# Pon este archivo junto a app.py y ejecuta:  python actualizar.py
import os, shutil
os.chdir(os.path.dirname(os.path.abspath(__file__)))
s = open("app.py", encoding="utf-8-sig").read()
if "def verificar_limites_integral" not in s:
    raise SystemExit("Este app.py no es el original o ya fue actualizado.")
shutil.copy("app.py", "app_respaldo.py")

def cambiar(ini, fin, nuevo):
    global s
    i = s.index(ini); j = s.index(fin, i)
    s = s[:i] + nuevo.strip("\n") + "\n\n\n" + s[j:]

s = s.replace("import statistics\n", "import statistics\nimport unicodedata\n")

cambiar("# La IA devuelve campos separados", "# Reglas de conversión", r'''
INSTRUCCION_FOTO = """Eres un transcriptor experto de matemáticas, impresas o a mano.
No resuelvas. Lee el primer ejercicio completo y devuelve SOLO un objeto JSON.
Primero copia en "transcripcion" todo el ejercicio en LaTeX, símbolo por símbolo,
y a partir de ella llena los demás campos:
{"transcripcion":"","tema":"","expresion":"","variable":"x","accion":"","orden_derivada":1,
"punto_evaluacion":"","punto_limite":"","lado_limite":"Ambos lados","es_definida":false,
"limite_inferior":"","limite_superior":"","resultado_indicado":"","figura":"",
"datos_geometria":{},"confianza":0.0,"duda":""}
tema: Aritmética, Álgebra, Ecuación lineal, Ecuación cuadrática, Funciones, Derivadas,
Integrales, Cálculo (límites), Trigonometría, Geometría o Estadística.
expresion, límites y puntos: texto plano, sin LaTeX ni Unicode: x^2, 3*x, (a)/(b), sqrt(x),
x^(1/3), abs(x), exp(x), ln(x), log(x, 10), sin(x)^2, asin(x), pi, oo.
Agrupa con paréntesis numeradores, denominadores, raíces y exponentes.
- Integrales: solo el integrando, sin el signo integral ni dx; variable es la del diferencial.
  limite_inferior es el número DEBAJO del signo y limite_superior el de ARRIBA.
- Derivadas: solo la función, sin d/dx. Límites: solo la función.
- lado_limite: "Ambos lados", "Izquierda" o "Derecha".
- Ecuaciones: ambos lados con =. Sistemas: separados por ";".
- accion (álgebra): Simplificar, Factorizar, Expandir, Resolver ecuación o Sistema de ecuaciones.
- Funciones: lo que va después de f(x)=. Estadística: números separados por comas.
- Geometría: figura y datos_geometria numéricos (lado, base, altura, radio, base_mayor,
  base_menor, lado_a, lado_b, lado_c, cateto_a, cateto_b, hipotenusa, largo, ancho, arista).
Una respuesta ya escrita va en resultado_indicado, no en expresion.
No inventes nada: si algo no se ve, déjalo vacío y explícalo en "duda"."""
''')

cambiar("def convertir_latex", "def partir_ecuacion", r'''
SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿˣ", "0123456789+-()nx")
FRACCIONES = {"½": "(1/2)", "⅓": "(1/3)", "⅔": "(2/3)", "¼": "(1/4)", "¾": "(3/4)", "⅕": "(1/5)"}
NOMBRES_ES.update({"asen": "asin", "atg": "atan", "cosec": "csc", "cotg": "cot"})
VOCABULARIO = set(FUNCIONES_SIMBOLICAS) | set(CONSTANTES_SIMBOLICAS) | set(NOMBRES_ES) | {
    "theta", "alpha", "beta", "gamma", "delta", "mu", "sigma"}
PATRON = re.compile("|".join(sorted(VOCABULARIO, key=len, reverse=True)) + "|[a-z]")


def convertir_latex(t):
    t = t.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    while r"\frac" in t:
        pos = t.find(r"\frac")
        a, p1 = _grupo_latex(t, pos + 5)
        b, p2 = _grupo_latex(t, p1)
        t = t[:pos] + f"(({a})/({b}))" + t[p2:]
    t = re.sub(r"\\sqrt\s*\[(\w+)\]\s*\{([^{}]*)\}", r"((\2)^(1/\1))", t)
    for viejo, nuevo in {r"\left": "", r"\right": "", r"\cdot": "*", r"\times": "*", r"\div": "/",
                         r"\lvert": "|", r"\rvert": "|", r"\infty": "oo", r"\operatorname": "",
                         r"\mathrm": "", r"\text": "", r"\,": " ", r"\;": " ", r"\!": ""}.items():
        t = t.replace(viejo, nuevo)
    return re.sub(r"\\([a-z]+)", r" \1 ", t).replace("{", "(").replace("}", ")")


def limpiar(texto):
    """Normaliza Unicode, LaTeX y escritura en español."""
    t = str(texto).strip().replace("º", "°")
    t = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁿˣ]+", lambda m: "^(" + m[0].translate(SUPER) + ")", t)
    for viejo, nuevo in FRACCIONES.items():
        t = t.replace(viejo, nuevo)
    t = unicodedata.normalize("NFKC", t).lower().replace("raíz", "raiz").replace("$", "")
    t = convertir_latex(t)
    t = re.sub(r"(?<![a-z])(sin|sen|cos|tan|tg)\s*\^\s*\(?\s*-\s*1\s*\)?", r"a\1", t)
    t = re.sub(r"∛\s*(\([^()]*\)|\d+|[a-z])", r"cbrt(\1)", t)
    t = re.sub(r"√\s*(\d+(?:\.\d+)?|π|[a-z](?![a-z])(?:\^\(\d+\))?)", r"sqrt(\1)", t)
    for viejo, nuevo in SIMBOLOS.items():
        t = t.replace(viejo, nuevo)
    t = re.sub(r"(?<=\d),(?=\d)", ".", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", t)
    return re.sub(r"\|([^|]+)\|", r"abs(\1)", t).strip()


def _separar_letras(m):
    """'xsenx' -> 'x sin x'; 'xy' -> 'x y'."""
    partes = PATRON.findall(m[0])
    if len(partes) > 1 and sum(len(p) == 1 for p in partes) > 4:
        raise ErrorDeEjercicio(f"No reconozco «{m[0]}».")
    return " ".join(NOMBRES_ES.get(p, p) for p in partes)


def leer(texto, evaluar=True):
    t = limpiar(texto)
    if not t:
        raise ErrorDeEjercicio("Escribe el ejercicio o reconoce una foto.")
    if len(t) > 500 or "=" in t:
        raise ErrorDeEjercicio("Escribe una sola expresión, sin = y no demasiado larga.")
    raros = set(re.findall(r"[^0-9a-z\s+\-*/^().,!]", t))
    if raros:
        raise ErrorDeEjercicio("No reconozco estos símbolos: " + " ".join(sorted(raros)))
    t = re.sub(r"(\d)(?=[a-z])", r"\1 ", re.sub(r"[a-z]+", _separar_letras, t))
    local = {**FUNCIONES_SIMBOLICAS, **CONSTANTES_SIMBOLICAS}
    for palabra in re.findall(r"[a-z]+", t):
        local.setdefault(palabra, Symbol(palabra))
    try:
        return parse_expr(t, local_dict=local, transformations=REGLAS, evaluate=evaluar)
    except Exception as error:
        raise ErrorDeEjercicio(f"No entendí «{texto}». Revisa paréntesis y signos.") from error
''')

cambiar("def lado_derecho", "def variable_de", r'''
def lado_derecho(texto):
    """Quita 'lim x->a', 'f(x)=' y 'd/dx'."""
    t = re.sub(r"^\s*l[ií]m(?:ite)?[_\s]*\(?\s*[a-z]\s*(?:→|->)\s*[^\s)]+\)?", "", str(texto), flags=re.I)
    return re.sub(r"^\s*(?:d\s*/\s*d[a-z]|\\frac\{d\}\{d[a-z]\})\s*", "", t.split("=")[-1], flags=re.I)
''')

# Se elimina la doble lectura de límites
cambiar("def verificar_limites_integral", "def pedir_a_la_ia", "")

cambiar("def pedir_a_la_ia", "def _numero_geometria", r'''
def preparar_imagen(bytes_imagen):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(bytes_imagen))).convert("RGBA")
    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img).convert("RGB")
    if max(img.size) < 1000:  # amplía recortes pequeños
        k = 1000 / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    img.thumbnail((2200, 2200))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=95)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def pedir_a_la_ia(bytes_imagen):
    clave = obtener_clave_gemini()
    if not clave:
        raise RuntimeError("Falta configurar GEMINI_API_KEY en Secrets.")
    payload = {
        "contents": [{"parts": [
            {"text": INSTRUCCION_FOTO},
            {"inline_data": {"mime_type": "image/jpeg", "data": preparar_imagen(bytes_imagen)}},
        ]}],
        # El límite incluye el razonamiento del modelo: debe ser amplio.
        "generationConfig": {"maxOutputTokens": 8192, "responseMimeType": "application/json"},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{obtener_modelo_gemini()}:generateContent"
    try:
        resp = requests.post(url, headers={"x-goog-api-key": clave}, json=payload, timeout=(15, 120))
    except requests.exceptions.RequestException as error:
        raise RuntimeError("No hubo respuesta de la IA. Revisa tu conexión e intenta otra vez.") from error
    if resp.status_code != 200:
        raise RuntimeError(f"Error de Gemini (HTTP {resp.status_code}): {resp.text[:250]}")
    try:
        texto = _texto_json_gemini(resp.json())
        r = json.loads(re.sub(r"^\s*```(?:json)?|```\s*$", "", texto).strip())
        r = r[0] if isinstance(r, list) else r
        for campo in ("expresion", "resultado_indicado", "limite_inferior", "limite_superior",
                      "punto_limite", "punto_evaluacion", "duda"):
            r[campo] = "" if r.get(campo) is None else str(r[campo]).strip()
        r["confianza"] = float(r.get("confianza") or 0)
    except (ValueError, TypeError, AttributeError, IndexError) as error:
        raise RuntimeError("La respuesta de la IA llegó incompleta. Intenta otra vez.") from error
    r["tema"] = normalizar_tema_ia(r.get("tema"))
    if not r["tema"] or (r["tema"] != "Geometría" and not r["expresion"]):
        raise RuntimeError("No pude leer el ejercicio. Toma la foto más cerca y sin sombras.")
    r["variable"] = str(r.get("variable") or "x")
    r["es_definida"] = (str(r.get("es_definida")).lower() in {"true", "si", "sí", "1"}
                        or bool(r["limite_inferior"] and r["limite_superior"]))
    if r["tema"] == "Integrales" and "=" in r["expresion"]:
        r["expresion"], resto = r["expresion"].split("=", 1)
        r["resultado_indicado"] = r["resultado_indicado"] or resto.strip()
    return r
''')

cambiar("def tema_integrales", "# ---------- Cálculo: límites", r'''
def tema_integrales(texto, definida, limite_a, limite_b, respuesta_indicada="", limites_confirmados=False):
    crudo = re.sub(r"[₀-₉]+", lambda m: "_(" + unicodedata.normalize("NFKC", m[0]) + ")", texto)
    t = limpiar(crudo).replace("(d)", "d")
    # Permite escribir ∫_0^1 x^2 dx directamente
    m = re.match(r"\s*(?:∫|int(?![a-z]))\s*(?:_\s*(\([^()]*\)|-?\w+)\s*\^\s*(\([^()]*\)|-?\w+))?", t)
    if m:
        t = t[m.end():]
        if m[1]:
            definida, limites_confirmados, limite_a, limite_b = True, True, m[1], m[2]
    if "=" in t:
        izq, der = t.split("=", 1)
        if re.fullmatch(r"\s*(?:[a-z]\s*\(\s*[a-z]\s*\)|y)\s*", izq):
            t = der
        else:
            t, respuesta_indicada = izq, respuesta_indicada or der
    var = None
    d = re.search(r"\*?\s*d\s*([a-z])\s*$", t)
    if d:
        var, t = d[1], t[:d.start()]
    n = re.match(r"[\s(]*d([a-z])\)?\s*/", t)  # dx/(...)
    if n:
        var, t = n[1], t[:n.start(1) - 1] + "1" + t[n.end(1):]
    f = leer(t.strip() or "1")
    v = Symbol(var) if var else variable_de(f)
    paso("Función a integrar:", rf"\int \left({latex(f)}\right) d{latex(v)}")

    F = integrate(f, v)
    exacta = not F.has(Integral)
    if exacta:
        for termino in sp.Add.make_args(f):
            st.latex(rf"\int {latex(termino)} \, d{latex(v)} = {latex(integrate(termino, v))}")
            st.caption(regla_integral(termino, v))

    if not definida:
        if not exacta:
            raise ErrorDeEjercicio("No encontré una antiderivada para esta función.")
        paso("Resultado:", rf"{latex(F)} + C")
        if respuesta_indicada:
            if simplify(diff(leer(respuesta_indicada), v) - f) == 0:
                st.success("La respuesta escrita es correcta. ✅")
            else:
                st.warning("La respuesta escrita no coincide.")
        return

    if not str(limite_a).strip() or not str(limite_b).strip():
        raise ErrorDeEjercicio("Falta el límite de abajo o el de arriba.")
    if not limites_confirmados:
        raise ErrorDeEjercicio("Revisa los límites y marca la casilla de confirmación.")
    a, b = leer(limite_a), leer(limite_b)
    if a.free_symbols or b.free_symbols:
        raise ErrorDeEjercicio("Los límites deben ser números o infinito (oo).")
    resultado = integrate(f, (v, a, b))
    if resultado.has(Integral):
        resultado = N(resultado, 10)
        st.caption("No hay forma exacta sencilla: este es un valor aproximado.")
    elif exacta:
        paso("Antiderivada F:", F)
    if resultado.has(oo, -oo, zoo, nan):
        st.warning("La integral diverge (no tiene un valor finito).")
        return
    paso("Resultado:", rf"\int_{{{latex(a)}}}^{{{latex(b)}}} {latex(f)} \, d{latex(v)} = {latex(resultado)}")
    if not resultado.is_Integer:
        paso("En decimales:", N(resultado, 10))
    if respuesta_indicada:
        if simplify(resultado - leer(respuesta_indicada)) == 0:
            st.success("La respuesta escrita es correcta. ✅")
        else:
            st.warning("La respuesta escrita no coincide con el cálculo.")
''')

# Límites laterales: SymPy lanza error con '+-' si son distintos
s = s.replace("    a = leer(punto_txt)\n", '    escrito = re.search(r"(?:→|->)\\s*([^\\s)]+)", texto)\n    a = leer(escrito[1] if escrito else punto_txt)\n')
i = s.index("    resultado = limit(f, v, a, direccion)\n"); j = s.index('    paso("Resultado:"', i)
s = s[:i] + '''    if direccion == "+-":
        izq, der = limit(f, v, a, "-"), limit(f, v, a, "+")
        if izq != der:
            paso("Los límites laterales son distintos: el límite NO existe.",
                 rf"\\text{{izquierda: }} {latex(izq)} \\qquad \\text{{derecha: }} {latex(der)}")
            return
        resultado = der
    else:
        resultado = limit(f, v, a, direccion)
''' + s[j:]

compile(s, "app.py", "exec")
open("app.py", "w", encoding="utf-8").write(s)
print("Listo. Tu versión anterior quedó en app_respaldo.py")
