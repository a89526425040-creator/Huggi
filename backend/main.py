import os
import re
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import HfApi, hf_hub_url

app = FastAPI(
    title="Huggi Agent API",
    version="0.2.0",
    description="On-demand backend for Huggi.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Huggi-Key"],
)


def require_app_key(x_huggi_key: Optional[str]) -> None:
    expected = os.getenv("HUGGI_API_KEY")
    if not expected:
        raise HTTPException(status_code=503, detail="Huggi API authentication is not configured")
    if not x_huggi_key or x_huggi_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing Huggi API key")


@app.get("/")
def root():
    return {"service": "huggi-agent", "status": "online"}


@app.get("/health")
def health():
    return {"ok": True, "service": "huggi-agent"}


@app.get("/api/agent/status")
def agent_status():
    return {
        "agent": "ready" if os.getenv("HUGGI_API_KEY") else "setup_required",
        "library_account_configured": bool(os.getenv("HF_LIBRARY_TOKEN")),
        "generator_account_configured": bool(os.getenv("HF_GENERATOR_TOKEN")),
        "generator_space_configured": bool(os.getenv("HF_GENERATOR_SPACE")),
    }


@app.get("/api/loras")
def list_loras(x_huggi_key: Optional[str] = Header(default=None)):
    """Return candidate LoRA model repositories visible to the library account."""
    require_app_key(x_huggi_key)
    token = os.getenv("HF_LIBRARY_TOKEN")
    if not token:
        raise HTTPException(status_code=503, detail="Library account token is not configured")

    try:
        api = HfApi(token=token)
        identity = api.whoami()
        username = identity.get("name")
        if not username:
            raise RuntimeError("Hugging Face did not return the account name")

        models = api.list_models(author=username, limit=100, sort="lastModified", direction=-1)
        results = []
        for model in models:
            try:
                info = api.model_info(model.id, files_metadata=False)
                siblings = getattr(info, "siblings", None) or []
                files = [item.rfilename for item in siblings if getattr(item, "rfilename", None)]
                weight_files = [
                    name for name in files
                    if name.lower().endswith((".safetensors", ".bin", ".pt", ".ckpt"))
                    and any(word in name.lower() for word in ("lora", "adapter", "lycoris", "pytorch_lora_weights"))
                ]
                tags = [str(tag) for tag in (getattr(info, "tags", None) or [])]
                tagged_lora = any("lora" in tag.lower() for tag in tags)
                if not weight_files and not tagged_lora:
                    continue
                if not weight_files:
                    # A tagged repository is shown only when it contains a recognizable weight file.
                    continue
                results.append({
                    "id": info.id,
                    "name": info.id.split("/", 1)[-1],
                    "url": f"https://huggingface.co/{info.id}",
                    "files": [
                        {
                            "filename": name,
                            "download_url": hf_hub_url(repo_id=info.id, filename=name),
                        }
                        for name in weight_files
                    ],
                    "tags": tags,
                    "last_modified": info.last_modified.isoformat() if info.last_modified else None,
                })
            except Exception:
                # One inaccessible or deleted repository must not break the whole list.
                continue

        return {"account": username, "count": len(results), "loras": results}
    except HTTPException:
        raise
    except Exception as exc:
        # Do not expose tokens or upstream response bodies in logs/API errors.
        raise HTTPException(status_code=502, detail=f"Could not read LoRA library from Hugging Face ({type(exc).__name__})")


class LoraLinkRequest(BaseModel):
    url: str


@app.post("/api/loras/resolve")
def resolve_lora_link(payload: LoraLinkRequest, x_huggi_key: Optional[str] = Header(default=None)):
    """Resolve one explicit Hugging Face model/file URL, including repositories outside the library account."""
    require_app_key(x_huggi_key)
    raw = payload.url.strip()
    match = re.fullmatch(
        r"(?:https?://)?(?:www\\.)?huggingface\\.co/([^/]+)/([^/]+)/(?:blob|resolve)/([^/]+)/(.+?)/?",
        raw,
    )
    if not match:
        raise HTTPException(status_code=400, detail="Нужна ссылка на файл Hugging Face вида /owner/repo/blob/branch/file.safetensors")
    owner, repo_name, revision, filename = match.groups()
    repo_id = f"{owner}/{repo_name}"
    if not filename.lower().endswith((".safetensors", ".bin", ".pt", ".ckpt")):
        raise HTTPException(status_code=400, detail="Ссылка должна вести на файл весов .safetensors, .bin, .pt или .ckpt")
    try:
        api = HfApi(token=os.getenv("HF_LIBRARY_TOKEN") or None)
        info = api.model_info(repo_id, revision=revision, files_metadata=False)
        siblings = getattr(info, "siblings", None) or []
        available = {item.rfilename for item in siblings if getattr(item, "rfilename", None)}
        if filename not in available:
            raise HTTPException(status_code=404, detail="Файл не найден в указанной версии репозитория")
        return {
            "id": info.id,
            "name": info.id.split("/", 1)[-1],
            "url": f"https://huggingface.co/{info.id}",
            "files": [{
                "filename": filename,
                "download_url": hf_hub_url(repo_id=info.id, filename=filename, revision=revision),
            }],
            "tags": [str(tag) for tag in (getattr(info, "tags", None) or [])],
            "revision": revision,
            "source": "external_link",
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Не удалось проверить LoRA в Hugging Face ({type(exc).__name__})")
