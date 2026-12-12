# Huggi Agent API

A lightweight on-demand Python API for the Huggi Android app.

## Run locally

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open `/health` to verify the service.

## Deploy to Render

1. In Render, choose **New → Blueprint**.
2. Connect the GitHub repository `a89526425040-creator/Huggi`.
3. Render detects the root `render.yaml` and creates the free `huggi-agent` web service.
4. Keep generated secrets in Render Environment; never commit Hugging Face tokens to Git.
5. Copy the deployed `https://...onrender.com` URL for the app integration.

The first version only provides health and configuration-status endpoints. LoRA discovery and generation endpoints will be added after the exact Fappity Space API contract is verified. The backend does not run image-generation models itself.
