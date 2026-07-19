# Try-on server (GlamTech / IDM-VTON)

This folder is the FastAPI app for the complete hybrid try-on pipeline.
Preprocessing (Stages 1–3) lives one level up in the repo root and is invoked
automatically by `app/stages/new_engine_bridge.py`.

See the **[root README](../README.md)** for clone → setup → test instructions.

```bash
# from this directory (after weights are installed)
cp -n .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 8000
# → http://localhost:8000/test1
```
