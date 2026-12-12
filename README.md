# MateFácil — versión para la nube

Aplicación educativa de matemáticas hecha con Python, Streamlit y SymPy. La lectura de fotografías usa Gemini en la nube; no requiere Ollama ni descargar modelos de IA en las computadoras de los usuarios.

## Ejecutar localmente

1. Instala Python 3.11 o 3.12.
2. Abre una terminal en esta carpeta.
3. Instala dependencias:

   ```bash
   pip install -r requirements.txt
   ```

4. Crea una clave de Gemini desde Google AI Studio: https://aistudio.google.com/app/apikey
5. Copia `.streamlit/secrets.toml.example` como `.streamlit/secrets.toml` y pega la clave.
6. Ejecuta:

   ```bash
   python -m streamlit run app.py
   ```

La clave es privada. No la compartas ni subas `secrets.toml` al repositorio.

## Publicar para compartir

1. Crea un repositorio en GitHub y sube `app.py`, `requirements.txt`, `README.md` y `.gitignore`.
2. Entra a https://share.streamlit.io/ e inicia sesión con GitHub.
3. Crea una app seleccionando el repositorio, rama `main` y archivo `app.py`.
4. En Advanced settings / Secrets, pega:

   ```toml
   GEMINI_API_KEY = "TU_CLAVE_DE_GEMINI"
   ```

5. Despliega. Streamlit generará un enlace `*.streamlit.app` para compartir.

Puedes mantener el repositorio privado y autorizar a Streamlit Community Cloud para acceder a repositorios privados. El enlace de la app y la visibilidad del código son controles distintos.

## Importante

- La aplicación requiere internet para reconocer fotos.
- Los cálculos que ya realiza SymPy siguen ejecutándose en el servidor Streamlit.
- La disponibilidad, velocidad y límites de Gemini dependen de la cuenta, modelo y cuota vigentes. No prometas uso ilimitado ni gratuito.
- La clave de API debe guardarse en Streamlit Secrets, nunca en `app.py` ni en GitHub.
