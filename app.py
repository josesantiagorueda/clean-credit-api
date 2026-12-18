"""API de Clean Credit: semáforo de crédito (POST /evaluar) y agente con Groq (POST /agente).

Basada en la plantilla de la Sesión 9 (Huella en Ruta). Necesita en la raíz del repositorio:
app.py, requirements.txt, modelo_credito.joblib (sección 16 del cuaderno) e index.html (el sitio web).
"""
import json
import logging
import os
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from openai import OpenAI, RateLimitError
from pydantic import BaseModel, Field, ValidationError, create_model

# ---------------------------------------------------------------- Modelo

paquete = joblib.load(Path(__file__).parent / "modelo_credito.joblib")
modelo = paquete["modelo"]
COLUMNAS = paquete["columnas"]
CORTE_VERDE, CORTE_ROJO = paquete["corte_verde"], paquete["corte_rojo"]
OPCIONES = paquete["opciones"]          # categorías válidas de cada variable de texto
RANGOS = paquete["rangos"]              # mínimo y máximo vistos en el entrenamiento
TASAS_ZONA = paquete["tasas_zona"]      # % real de clase 1 en cada zona (conjunto de prueba)
TASA_GENERAL = paquete["tasa_general"]

BINARIAS = ["Own_car", "Own_property", "Work_phone", "Phone", "Email"]
# El sitio y el agente muestran el ingreso en COP con un 0 más que la escala del dataset
FACTOR_COP = 10
CATEGORICAS = list(OPCIONES)
NUMERICAS = [c for c in COLUMNAS if c not in BINARIAS + CATEGORICAS]

DESCRIPCIONES = {
    "Own_car": "Tiene carro (0 = no, 1 = sí)",
    "Own_property": "Tiene vivienda propia (0 = no, 1 = sí)",
    "Work_phone": "Tiene teléfono del trabajo (0 = no, 1 = sí)",
    "Phone": "Tiene teléfono fijo (0 = no, 1 = sí)",
    "Email": "Tiene correo electrónico (0 = no, 1 = sí)",
    "Num_children": "Número de hijos",
    "Num_family": "Tamaño de la familia, incluido el cliente",
    "Account_length": "Antigüedad de la cuenta (unidad del dataset, 0 a 60)",
    "Total_income": "Ingreso total en pesos colombianos (COP)",
    "Age": "Edad en años",
    "Years_employed": "Años empleado (0 si es pensionado)",
    "Income_type": "Tipo de ingreso",
    "Education_type": "Nivel educativo",
    "Family_status": "Estado civil",
    "Housing_type": "Tipo de vivienda",
    "Occupation_type": "Ocupación",
}

MENSAJES_ZONA = {
    "Verde": "Riesgo bajo según el modelo: se puede seguir con el proceso normal.",
    "Amarillo": "Caso dudoso: pasa a revisión de un experto.",
    "Rojo": "Riesgo alto según el modelo: revisar con detalle antes de decidir. No es un rechazo automático.",
}

# Modelo de datos del cliente, construido a partir de las columnas guardadas en el paquete
_campos = {}
for c in COLUMNAS:
    if c in BINARIAS:
        _campos[c] = (int, Field(ge=0, le=1, description=DESCRIPCIONES.get(c, c)))
    elif c in CATEGORICAS:
        _campos[c] = (Literal[tuple(OPCIONES[c])], Field(description=DESCRIPCIONES.get(c, c)))
    else:
        _campos[c] = (float, Field(ge=0, description=DESCRIPCIONES.get(c, c)))
Cliente = create_model("Cliente", **_campos)


def asignar_zona(puntaje: float) -> str:
    if puntaje < CORTE_VERDE:
        return "Verde"
    if puntaje >= CORTE_ROJO:
        return "Rojo"
    return "Amarillo"


def factores(datos: dict, n: int = 4) -> list[dict]:
    """Variables que más mueven el puntaje de este cliente frente a un cliente promedio."""
    prep, logreg = modelo.named_steps["prep"], modelo.named_steps["modelo"]
    nombres = prep.get_feature_names_out()
    x = prep.transform(pd.DataFrame([datos])[COLUMNAS])[0]
    coef = logreg.coef_[0]
    aportes = {}
    for nombre, valor, w in zip(nombres, x, coef):
        bloque, resto = nombre.split("__", 1)
        if bloque == "cat":
            var = next(c for c in CATEGORICAS if resto.startswith(c + "_"))
            aportes.setdefault(var, []).append(w * valor - w / max(1, sum(f.startswith("cat__" + var + "_") for f in nombres)))
        else:
            aportes[resto] = [w * valor]
    total = sorted(((v, sum(a)) for v, a in aportes.items()), key=lambda t: -abs(t[1]))[:n]
    return [{"variable": DESCRIPCIONES.get(v, v), "valor": round(datos[v] * FACTOR_COP) if v == "Total_income" else datos[v], "efecto": "sube el riesgo" if a > 0 else "baja el riesgo",
             "peso": round(float(a), 3)} for v, a in total]


def incoherencias(datos: dict) -> list[str]:
    """Combinaciones imposibles que el modelo aceptaría y que dan puntajes absurdos."""
    errores = []
    if "Num_children" in datos and datos["Num_family"] < datos["Num_children"] + 1:
        errores.append("El tamaño de la familia debe ser al menos el número de hijos + 1.")
    if datos["Years_employed"] > max(datos["Age"] - 14, 0):
        errores.append("Los años empleado no pueden superar la edad menos 14.")
    return errores


def evaluar(cliente) -> dict:
    datos = cliente.model_dump()
    errores = incoherencias(datos)
    if errores:
        raise ValueError(" ".join(errores))
    puntaje = float(modelo.predict_proba(pd.DataFrame([datos])[COLUMNAS])[0, 1])
    zona = asignar_zona(puntaje)
    fuera = [c for c in NUMERICAS if c in RANGOS and not RANGOS[c][0] <= datos[c] <= RANGOS[c][1]]
    avisos = []
    if datos["Income_type"] == "Student" or datos["Education_type"] == "Academic degree":
        avisos.append("Hay muy pocos clientes con este perfil en los datos: resultado poco confiable.")
    return {
        "zona": zona,
        "puntaje": round(puntaje, 3),  # puntaje de riesgo, no es una probabilidad real
        "factores": factores(datos),
        "mensaje": MENSAJES_ZONA[zona],
        "pct_real_clase_1_en_zona": TASAS_ZONA.get(zona),
        "pct_real_clase_1_general": round(TASA_GENERAL, 1),
        "variables_fuera_de_rango": fuera,
        "avisos": avisos,
    }


# ---------------------------------------------------------------- Aplicación

DOCS = os.getenv("DOCS_ACTIVAS", "true").lower() == "true"
app = FastAPI(
    title="API de Clean Credit",
    description="Semáforo de crédito (orientación, no decisión oficial) y agente conversacional.",
    docs_url="/docs" if DOCS else None,
    redoc_url=None,
    openapi_url="/openapi.json" if DOCS else None,
)

# CORS: qué sitios web pueden llamar la API desde el navegador.
# En Render defina ORIGENES con la dirección de su sitio (sin "/" al final).
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ORIGENES", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def verificar_clave(x_api_key: str = Header(default="")):
    # Solo se exige si en el servidor existe la variable API_KEY
    clave = os.getenv("API_KEY")
    if clave and x_api_key != clave:
        raise HTTPException(status_code=401, detail="Clave no válida")


PAGINA = Path(__file__).parent / "index.html"


@app.get("/", include_in_schema=False)
def inicio():
    # La misma API publica el sitio web: una sola dirección para la página, el modelo y el agente
    if PAGINA.exists():
        return FileResponse(PAGINA, media_type="text/html")
    return {"estado": "API de Clean Credit en funcionamiento"}


@app.get("/estado")
def estado():
    return {"estado": "API de Clean Credit en funcionamiento", "columnas": COLUMNAS}


@app.get("/opciones")
def opciones():
    """Valores válidos de las variables de texto y rangos de las numéricas (útil para formularios)."""
    return {"categorias": OPCIONES, "rangos": RANGOS, "binarias": BINARIAS}


# ---------------------------------------------------------------- Límites de uso

LIMITES = {
    "agente": (int(os.getenv("AGENTE_MAX_POR_MIN", "20")),
               int(os.getenv("AGENTE_MAX_POR_DIA", "100")),
               int(os.getenv("AGENTE_MAX_GLOBAL_DIA", "300"))),
    "evaluar": (int(os.getenv("EVALUAR_MAX_POR_MIN", "30")),
                int(os.getenv("EVALUAR_MAX_POR_DIA", "500")),
                int(os.getenv("EVALUAR_MAX_GLOBAL_DIA", "3000"))),
}
registros = {n: defaultdict(deque) for n in LIMITES}
contadores = {n: {"dia": "", "n": 0} for n in LIMITES}


def ip_cliente(request: Request) -> str:
    # Render agrega la IP real al final de X-Forwarded-For; las anteriores las puede escribir el visitante.
    partes = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    if partes:
        return partes[-1]
    return request.client.host if request.client else "desconocida"


def limitar(request: Request, nombre: str):
    por_min, por_dia, por_dia_global = LIMITES[nombre]
    registro, cont = registros[nombre], contadores[nombre]
    ahora = time.time()
    hoy = time.strftime("%Y-%m-%d", time.gmtime(ahora))
    if cont["dia"] != hoy:
        cont.update(dia=hoy, n=0)
    if cont["n"] >= por_dia_global:
        raise HTTPException(429, "El servicio alcanzó su límite diario. Intente mañana.")
    cola = registro[ip_cliente(request)]
    while cola and ahora - cola[0] > 86400:
        cola.popleft()
    if len(cola) >= por_dia or sum(1 for t in cola if ahora - t < 60) >= por_min:
        raise HTTPException(429, "Demasiadas consultas. Espere un momento e intente de nuevo.")
    cola.append(ahora)
    cont["n"] += 1
    if len(registro) > 5000:
        for k in [k for k, v in registro.items() if not v or ahora - v[-1] > 86400]:
            del registro[k]


def limitar_evaluar(request: Request):
    limitar(request, "evaluar")


@app.post("/evaluar", dependencies=[Depends(verificar_clave), Depends(limitar_evaluar)])
def evaluar_endpoint(cliente: Cliente):
    """Devuelve la zona del semáforo (verde / amarillo / rojo) para un cliente."""
    try:
        return evaluar(cliente)
    except ValueError as e:
        raise HTTPException(422, str(e))


# ---------------------------------------------------------------- Agente

MODELO_AGENTE = os.getenv("AGENTE_MODELO", "openai/gpt-oss-120b")
INSTRUCCIONES_BASE = ("Eres el asistente de Clean Credit. Responde en español, en texto plano y en pocas "
                      "frases. Usa la herramienta evaluar_credito; nunca inventes resultados.")
RUTA_SECRETA = Path("/etc/secrets/instrucciones.txt")


def instrucciones() -> str:
    # Las instrucciones completas viven en Render: variable INSTRUCCIONES o Secret File instrucciones.txt.
    texto = os.getenv("INSTRUCCIONES", "").strip()
    if texto:
        return texto
    try:
        texto = RUTA_SECRETA.read_text(encoding="utf-8").strip()
    except OSError:
        texto = ""
    return texto or INSTRUCCIONES_BASE


def _propiedad(c):
    if c in BINARIAS:
        return {"type": "integer", "enum": [0, 1], "description": DESCRIPCIONES[c]}
    if c in CATEGORICAS:
        return {"type": "string", "enum": OPCIONES[c], "description": DESCRIPCIONES[c]}
    return {"type": "number", "description": DESCRIPCIONES[c]}


HERRAMIENTAS = [
    {
        "type": "function",
        "function": {
            "name": "evaluar_credito",
            "description": "Calcula la zona del semáforo de crédito (Verde, Amarillo o Rojo) de un cliente "
                           "con el modelo entrenado de Clean Credit.",
            "parameters": {
                "type": "object",
                "properties": {c: _propiedad(c) for c in COLUMNAS},
                "required": COLUMNAS,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "explicar_semaforo",
            "description": "Devuelve cómo se definen las zonas del semáforo y qué tan distinto es el riesgo "
                           "real en cada una.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def explicar_semaforo() -> dict:
    return {
        "zonas": {
            "Verde": "25 % de clientes con menor puntaje del modelo",
            "Amarillo": "50 % intermedio: pasa a revisión de un experto",
            "Rojo": "25 % de clientes con mayor puntaje del modelo",
        },
        "pct_real_clase_1_por_zona": TASAS_ZONA,
        "pct_real_clase_1_general": round(TASA_GENERAL, 1),
        "modelo": ("regresión logística con pesos por clase y regularización; no usa género, desempleo ni número de "
                   "hijos; el ingreso entra en logaritmo; categorías con menos de 30 "
                   "clientes se agrupan"),
        "variables_usadas": [DESCRIPCIONES.get(c, c) for c in COLUMNAS],
        "roc_auc_prueba": round(paquete.get("auc_prueba", 0.55), 3),
        "advertencia": "La señal es débil (ROC-AUC, área bajo la curva ROC, cercano a 0,55; 0,5 es azar): orienta, no decide.",
    }


def ejecutar_herramienta(nombre: str, argumentos: str) -> dict:
    try:
        args = json.loads(argumentos or "{}")
        if nombre == "evaluar_credito":
            if "Total_income" in args:  # el agente recibe el ingreso en COP, como lo ve el usuario
                args["Total_income"] = float(args["Total_income"]) / FACTOR_COP
            return evaluar(Cliente(**args))
        if nombre == "explicar_semaforo":
            return explicar_semaforo()
        return {"error": "Herramienta desconocida."}
    except ValidationError as e:
        campos = sorted({str(err["loc"][0]) for err in e.errors() if err.get("loc")})
        return {"error": "Datos faltantes o no válidos.", "campos": campos}
    except ValueError as e:
        return {"error": f"Datos incoherentes: {e} Pida al usuario que los corrija."}
    except TypeError:
        return {"error": "Argumentos no válidos. Verifique los datos e intente de nuevo."}


class Mensaje(BaseModel):
    rol: Literal["usuario", "agente"]
    contenido: str = Field(min_length=1, max_length=500)


class Conversacion(BaseModel):
    mensajes: list[Mensaje] = Field(min_length=1, max_length=12)


def cliente_groq() -> OpenAI:
    if os.getenv("AGENTE_ACTIVO", "true").lower() == "false":
        raise HTTPException(503, "El agente está temporalmente fuera de servicio.")
    clave = os.getenv("GROQ_API_KEY")
    if not clave:
        raise HTTPException(503, "El agente no está configurado.")
    return OpenAI(api_key=clave, base_url="https://api.groq.com/openai/v1", timeout=30)


# Variables que no se usan para justificar decisiones de crédito en las recomendaciones
SENSIBLES = {DESCRIPCIONES["Age"], DESCRIPCIONES["Family_status"]}

INSTRUCCIONES_RECOMENDAR = (
    "Eres un analista de crédito sénior que apoya a otro analista. Recibes el resultado del semáforo de Clean Credit "
    "(modelo de machine learning) para un cliente. Escribe en español, texto plano, sin Markdown: primero una frase que "
    "resuma el resultado como orientación, luego de 3 a 5 recomendaciones prácticas que empiecen con guion: qué verificar, "
    "qué soportes pedir y qué preguntar al cliente, conectadas con los factores que recibes. No apruebes ni rechaces el "
    "crédito, no inventes cifras ni normas y no menciones género, estado civil ni edad como razón para decidir. "
    "Máximo 140 palabras.")


@app.post("/recomendar", dependencies=[Depends(verificar_clave)])
def recomendar(cliente_datos: Cliente, request: Request):
    """Evalúa al cliente con el modelo entrenado y pide al modelo de frontera (Groq) recomendaciones para el analista."""
    try:
        resultado = evaluar(cliente_datos)
    except ValueError as e:
        raise HTTPException(422, str(e))
    cliente = cliente_groq()
    limitar(request, "agente")
    contexto = {"zona": resultado["zona"], "mensaje": resultado["mensaje"],
                "pct_real_clase_1_en_zona": resultado["pct_real_clase_1_en_zona"],
                "pct_real_clase_1_general": resultado["pct_real_clase_1_general"],
                "factores_principales": [f for f in resultado["factores"] if f["variable"] not in SENSIBLES],
                "avisos": resultado["avisos"]}
    extra = {"reasoning_effort": "low"} if "gpt-oss" in MODELO_AGENTE else {}
    try:
        r = cliente.chat.completions.create(
            model=MODELO_AGENTE, temperature=0.4, max_completion_tokens=700, extra_body=extra,
            messages=[{"role": "system", "content": INSTRUCCIONES_RECOMENDAR},
                      {"role": "user", "content": json.dumps(contexto, ensure_ascii=False)}])
        texto = (r.choices[0].message.content or "").strip()
    except RateLimitError:
        raise HTTPException(503, "El modelo de IA está saturado. Intente de nuevo en unos minutos.")
    except Exception:
        logging.exception("Error al pedir recomendaciones")
        raise HTTPException(502, "No fue posible generar las recomendaciones. Intente de nuevo.")
    return {**resultado, "recomendaciones": texto or "No se pudieron generar recomendaciones."}


@app.post("/agente")
def agente(c: Conversacion, request: Request):
    cliente = cliente_groq()
    if c.mensajes[-1].rol != "usuario":
        raise HTTPException(422, "El último mensaje debe ser del usuario.")
    limitar(request, "agente")

    mensajes = [{"role": "system", "content": instrucciones()}] + [
        {"role": "user" if m.rol == "usuario" else "assistant", "content": m.contenido}
        for m in c.mensajes
    ]
    extra = {"reasoning_effort": "low"} if "gpt-oss" in MODELO_AGENTE else {}
    try:
        for _ in range(5):
            r = cliente.chat.completions.create(
                model=MODELO_AGENTE, messages=mensajes, tools=HERRAMIENTAS,
                tool_choice="auto", max_completion_tokens=800, temperature=0.3,
                extra_body=extra)
            msg = r.choices[0].message
            if not msg.tool_calls:
                texto = (msg.content or "").strip()
                return {"respuesta": texto or "No pude generar una respuesta. Intente reformular la pregunta."}
            mensajes.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": t.id, "type": "function",
                                "function": {"name": t.function.name, "arguments": t.function.arguments}}
                               for t in msg.tool_calls]})
            for t in msg.tool_calls:
                mensajes.append({
                    "role": "tool", "tool_call_id": t.id, "name": t.function.name,
                    "content": json.dumps(ejecutar_herramienta(t.function.name, t.function.arguments),
                                          ensure_ascii=False)})
        return {"respuesta": "La consulta requirió demasiados pasos. Intente con una pregunta más simple."}
    except RateLimitError:
        raise HTTPException(503, "El agente está saturado. Intente de nuevo en unos minutos.")
    except Exception:
        logging.exception("Error al consultar el modelo del agente")
        raise HTTPException(502, "No fue posible consultar al agente. Intente de nuevo.")
