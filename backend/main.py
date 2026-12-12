import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Huggi Agent API",
    version="0.1.0",
    description="On-demand backend for Huggi. Heavy image generation stays on the selected Hugging Face Space.",
)

# The Android WebView and future web clients call this API.
# Restrict origins later when the production app domain is established.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Huggi-Key"],
)


@app.get("/")
def root():
    return {
        "service": "huggi-agent",
        "status": "online",
        "message": "Huggi agent API is running.",
    }


@app.get("/health")
def health():
    return {"ok": True, "service": "huggi-agent"}


@app.get("/api/agent/status")
def agent_status():
    # Report configuration state only. Never return secret values.
    return {
        "agent": "ready" if os.getenv("HUGGI_API_KEY") else "setup_required",
        "library_account_configured": bool(os.getenv("HF_LIBRARY_TOKEN")),
        "generator_account_configured": bool(os.getenv("HF_GENERATOR_TOKEN")),
        "generator_space_configured": bool(os.getenv("HF_GENERATOR_SPACE")),
    }
