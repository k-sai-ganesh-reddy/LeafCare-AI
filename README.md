# LeafCare AI V9
Upgrade source, preserving V8 CSS 3D UI, camera, speech, translations and model pipeline. Existing trained model files are not included. Extract over a backed-up project or copy models/leafcare.keras and models/classes.json into this folder (and leafcare.tflite if using TFLite). No retraining needed.

## Windows local setup
Install PostgreSQL and create a database named leafcare using pgAdmin. Create a dedicated database user with ownership of that database. In PowerShell (Python 3.11 virtual environment active):
```
python -m pip install -r requirements.txt
$env:DATABASE_URL='postgresql://leafcare_user:YOUR_URL_ENCODED_PASSWORD@localhost:5432/leafcare'
$env:PUBLIC_ORIGIN='http://127.0.0.1:8009'
$env:AI_MODE='hybrid'
$env:OLLAMA_MODEL='qwen2.5:1.5b'
$env:GEMINI_API_KEY='YOUR_KEY'
ollama pull qwen2.5:1.5b
python -m uvicorn mobile:app --host 127.0.0.1 --port 8009
```
Omit GEMINI_API_KEY for local-only operation or set AI_MODE=local. Cloud fallback transmits question and scan text, not the image. Browser voice may use external speech services. Use the exact origin configured. Tables are created at startup. V8 SQLite accounts are not migrated; register again. Signed-in history is stored in PostgreSQL; guest history remains on device. Existing device history is not imported.

## Render
Create a persistent PostgreSQL database (check plan retention and cost), use its connection URL as DATABASE_URL in existing service environment. Set PUBLIC_ORIGIN to the exact HTTPS service URL, AI_MODE=cloud, GEMINI_API_KEY and GEMINI_MODEL to a model available to your key. Set Python 3.11.9, build pip install -r requirements.txt, start uvicorn mobile:app --host 0.0.0.0 --port $PORT. Health /api/health. Keep existing trained model files in deployment. Never commit secrets or database dumps. Render free compute may run out of memory with TensorFlow. Verify model files and actual predictions, not just health. Use TFLite only after comparison tests. render.yaml is an optional new-service blueprint, not needed for existing service.

## Verification
Register two accounts; verify logout and separate histories, reload on another browser, test clearing history, incorrect password, cross-origin POST rejection, Ollama response, Gemini cloud response, camera, language, speech and CSV. Python compilation and JS syntax checked; live PostgreSQL, model, browser and provider integration not tested in build environment. Prototype security includes scrypt, hashed session tokens, strict cookies, origin checks and basic database-backed rate limits; no email verification, recovery, MFA or distributed abuse protection. Review before public production use. V8 translations are partial. Server metrics are process-local. Health checks model file presence, not inference readiness.
