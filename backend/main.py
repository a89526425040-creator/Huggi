import os
import re
from typing import Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import HfApi, hf_hub_url

# Generator-account vault: credentials are encrypted at rest in Render PostgreSQL.
# This vault does not rotate accounts to evade exhausted free-tier quotas.
def _accounts_db_connection():
    import psycopg
    from psycopg.rows import dict_row
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(status_code=503, detail="DATABASE_URL is not configured")
    if database_url.startswith("postgres://"):
        database_url = "postgresql://" + database_url[len("postgres://"):]
    return psycopg.connect(database_url, row_factory=dict_row)


def _token_cipher():
    import base64
    import hashlib
    from cryptography.fernet import Fernet
    secret = os.getenv("HUGGI_TOKEN_ENCRYPTION_KEY")
    if not secret or len(secret) < 32:
        raise HTTPException(status_code=503, detail="HUGGI_TOKEN_ENCRYPTION_KEY must contain at least 32 characters")
    # Derive a valid Fernet key from a long random Render-generated secret.
    key = base64.urlsafe_b64encode(hashlib.sha256(secret.encode("utf-8")).digest())
    return Fernet(key)


def _ensure_accounts_table():
    with _accounts_db_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS generator_accounts (
                id BIGSERIAL PRIMARY KEY,
                label TEXT NOT NULL,
                hf_username TEXT NOT NULL,
                token_ciphertext TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS generator_accounts_label_uq ON generator_accounts (lower(label))")
        conn.execute("ALTER TABLE generator_accounts ADD COLUMN IF NOT EXISTS successful_generations INTEGER NOT NULL DEFAULT 0")
        conn.execute("ALTER TABLE generator_accounts ADD COLUMN IF NOT EXISTS quota_blocked BOOLEAN NOT NULL DEFAULT FALSE")
        conn.execute("ALTER TABLE generator_accounts ADD COLUMN IF NOT EXISTS quota_blocked_at TIMESTAMPTZ")
        conn.execute("UPDATE generator_accounts SET quota_blocked_at = updated_at WHERE quota_blocked = TRUE AND quota_blocked_at IS NULL")


def _generation_limit():
    try:
        value = int(os.getenv("HUGGI_GENERATIONS_PER_ACCOUNT", "8"))
        return max(1, min(value, 1000))
    except (TypeError, ValueError):
        return 8


def _quota_retry_minutes():
    """Retry a quota-blocked account periodically instead of blocking it forever."""
    try:
        value = int(os.getenv("HUGGI_QUOTA_RETRY_MINUTES", "60"))
        return max(5, min(value, 1440))
    except (TypeError, ValueError):
        return 60


def _get_active_generator_account():
    """Select the first eligible account and automatically retry expired quota blocks."""
    _ensure_accounts_table()
    limit = _generation_limit()
    retry_minutes = _quota_retry_minutes()
    with _accounts_db_connection() as conn:
        # A quota block is temporary: after the retry window, let the account try again.
        conn.execute(
            """UPDATE generator_accounts
               SET quota_blocked = FALSE, quota_blocked_at = NULL,
                   successful_generations = 0, updated_at = NOW()
               WHERE quota_blocked = TRUE
                 AND quota_blocked_at <= NOW() - (%s * INTERVAL '1 minute')""",
            (retry_minutes,),
        )
        row = conn.execute(
            """SELECT id, label, hf_username, token_ciphertext, successful_generations
               FROM generator_accounts
               WHERE successful_generations < %s AND quota_blocked = FALSE
               ORDER BY id LIMIT 1""",
            (limit,),
        ).fetchone()
        if not row:
            # Every available account completed its batch: start the sequence again.
            conn.execute("UPDATE generator_accounts SET successful_generations = 0, updated_at = NOW() WHERE quota_blocked = FALSE")
            row = conn.execute(
                """SELECT id, label, hf_username, token_ciphertext, successful_generations
                   FROM generator_accounts WHERE quota_blocked = FALSE ORDER BY id LIMIT 1"""
            ).fetchone()
    if row:
        row["token"] = _token_cipher().decrypt(row["token_ciphertext"].encode("ascii")).decode("utf-8")
    return row


def _mark_generator_quota_exhausted(account_id: int):
    with _accounts_db_connection() as conn:
        conn.execute(
            """UPDATE generator_accounts
               SET quota_blocked = TRUE, quota_blocked_at = NOW(), updated_at = NOW()
               WHERE id = %s""",
            (account_id,),
        )


def _is_quota_exhaustion_error(error: Exception) -> bool:
    message = str(error).lower()
    # HTTPError bodies can carry the actual quota message even when the status
    # line itself only says 429/503. Read the body before classifying it.
    try:
        body = error.read().decode("utf-8", errors="replace").lower()
        message += " " + body[:4000]
    except Exception:
        pass
    markers = ("zerogpu quota", "zero gpu quota", "quota exceeded", "quota exhausted",
               "daily quota", "daily limit", "overquota", "insufficient credits",
               "not enough credits", "credits exhausted", "gpu-seconds exhausted",
               "gpu seconds exhausted", "квота zerogpu", "zerogpu 配额不足",
               "配额不足", "配额已用完", "配额耗尽")
    return any(marker in message for marker in markers)


def _get_generator_token():
    """Return the token for the currently active vault account."""
    account = _get_active_generator_account()
    if account:
        return account["token"]
    with _accounts_db_connection() as conn:
        saved_accounts = conn.execute("SELECT COUNT(*) AS n FROM generator_accounts").fetchone()["n"]
    return None if saved_accounts else os.getenv("HF_GENERATOR_TOKEN")


def _record_successful_generation(account_id: int):
    """Count only a generation that returned at least one valid image."""
    with _accounts_db_connection() as conn:
        conn.execute(
            """UPDATE generator_accounts
               SET successful_generations = successful_generations + 1, updated_at = NOW()
               WHERE id = %s""",
            (account_id,),
        )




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


@app.get("/api/space/schema")
def space_schema():
    """Read-only diagnostic: expose the public Gradio API schema, never credentials."""
    import json
    import urllib.error
    import urllib.request

    token = _get_generator_token()
    if not token:
        raise HTTPException(status_code=503, detail="Generator account token is not configured")

    # Snapshot this exact account before queueing. The quota endpoint is account-level.
    quota_before = _read_zero_gpu_quota(token)

    # Fixed diagnostic target; this endpoint does not accept arbitrary hosts.
    base = "https://seano12138-krea-2-turbo-v2-improved.hf.space"
    headers = {
        "X-HF-Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "User-Agent": "Huggi-Agent/0.2",
    }

    def get_json(path):
        request = urllib.request.Request(base + path, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{path} returned HTTP {exc.code}") from None
        except Exception as exc:
            raise RuntimeError(f"{path} request failed ({type(exc).__name__})") from None

    try:
        info = get_json("/gradio_api/info")
        config = get_json("/config")
        # Return the endpoint signatures and dependency IDs only; omit the rest
        # of the Space config and all request headers/credentials.
        dependencies = []
        for dep in config.get("dependencies", []):
            dependencies.append({
                "id": dep.get("id"),
                "api_name": dep.get("api_name"),
                "inputs": dep.get("inputs", []),
                "outputs": dep.get("outputs", []),
                "queue": dep.get("queue"),
            })
        return {
            "space": "SeanO12138/Krea-2-Turbo_v2-improved",
            "api_info": info,
            "dependencies": dependencies,
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not inspect Krea 2 Space API ({str(exc)})") from None



def _resolve_space_base(raw_url: Optional[str] = None) -> str:
    """Accept only Hugging Face Spaces URLs; never allow arbitrary outbound hosts."""
    import urllib.parse

    default_base = "https://jaxk49-krea-2-turbo-v2.hf.space"
    if not raw_url or not raw_url.strip():
        return default_base
    raw = raw_url.strip()
    if len(raw) > 500:
        raise HTTPException(status_code=400, detail="Ссылка на Space слишком длинная")
    parsed = urllib.parse.urlparse(raw if "://" in raw else "https://" + raw)
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443):
        raise HTTPException(status_code=400, detail="Используй HTTPS-ссылку на Hugging Face Space")
    host = (parsed.hostname or "").lower()
    if host.endswith(".hf.space") and host.count(".") >= 2:
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise HTTPException(status_code=400, detail="Для прямой ссылки hf.space укажи только адрес Space без дополнительных путей")
        return "https://" + host
    if host == "huggingface.co":
        parts = [part for part in parsed.path.strip("/").split("/") if part]
        if len(parts) == 3 and parts[0] == "spaces":
            owner, space_name = parts[1], parts[2]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", owner) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}", space_name):
                raise HTTPException(status_code=400, detail="Некорректное имя Space в ссылке")
            slug = re.sub(r"[^a-z0-9]+", "-", f"{owner}-{space_name}".lower()).strip("-")
            return f"https://{slug}.hf.space"
    raise HTTPException(
        status_code=400,
        detail="Вставь прямую ссылку вида https://owner-space.hf.space или страницу https://huggingface.co/spaces/owner/space"
    )


_HUGGI_FIELD_KEYS = {
    "prompt", "mode", "edit_prompt", "context", "width", "height", "steps", "guidance", "sampler",
    "scheduler", "seed", "randomize_seed", "gen_budget", "loras",
}

_HUGGI_PARAM_ALIASES = {
    "prompt": ("positive prompt", "text prompt", "description", "prompt"),
    "mode": ("mode", "模式"),
    "edit_prompt": ("edit prompt", "editing instruction", "编辑指令"),
    "context": ("context", "语境"),
    "width": ("width", "image width", "resolution width"),
    "height": ("height", "image height", "resolution height"),
    "steps": ("steps", "step", "inference steps", "sampling steps", "number of steps"),
    "guidance": ("cfg", "cfg scale", "guidance", "guidance scale", "classifier free guidance"),
    "sampler": ("sampler", "sampling method", "sampling algorithm"),
    "scheduler": ("scheduler", "schedule", "noise scheduler"),
    "randomize_seed": ("randomize seed", "random seed toggle", "randomize"),
    "seed": ("seed", "random seed"),
    "gen_budget": ("gpu budget", "gpu seconds", "generation budget"),
    "loras": ("custom hugging face loras", "custom hf loras", "custom loras", "custom lora", "lora models", "lora files", "lora data"),
}

def _normalise_param_name(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

def _component_metadata(component):
    props = component.get("props") or {}
    return " ".join(str(props.get(k) or "") for k in ("label", "name", "elem_id", "info", "description"))

def _huggi_key_for_component(component):
    name = _normalise_param_name(_component_metadata(component))
    if not name or "negative" in name:
        return None
    for key, aliases in _HUGGI_PARAM_ALIASES.items():
        for alias in aliases:
            if _normalise_param_name(alias) == name or _normalise_param_name(alias) in name:
                return key
    return None

def _first_text_input_position(dependency, components):
    """Fallback for Gradio Spaces whose component labels are omitted from /config."""
    for position, component_id in enumerate(dependency.get("inputs") or []):
        component = components.get(component_id, {})
        kind = str(component.get("type") or "").lower()
        if kind in ("textbox", "text", "textarea") or "textbox" in kind:
            return position
    return None

def _supported_huggi_fields(dependency, components, api_mode="wrapper"):
    supported = set()
    inputs = dependency.get("inputs") or []
    if api_mode == "run":
        # The full /run OpenAPI exposes these user-facing controls plus the custom
        # Hugging Face LoRA dataframe. The Space's private LoRA sliders stay hidden.
        return {
            "mode", "prompt", "edit_prompt", "image", "image2", "width", "height",
            "megapixels", "grounding_resolution", "reference_strength",
            "reference_strength_2", "steps", "guidance", "sampler", "scheduler",
            "seed", "randomize_seed", "gen_budget", "base_model", "loras",
            "context", "shot", "camera", "lighting", "lens", "skin_texture",
            "auto_trigger_words", "variables",
        }
    prompt_position = _first_text_input_position(dependency, components)
    for position, component_id in enumerate(inputs):
        component = components.get(component_id, {})
        key = _huggi_key_for_component(component)
        if key is None and position == prompt_position:
            key = "prompt"
        if key:
            supported.add(key)
    return supported

def _default_for_gradio_component(component):
    props = component.get("props") or {}
    kind = str(component.get("type") or "").lower()
    current = props.get("value")
    if current is not None:
        return current
    if "checkbox" in kind:
        return False
    if "dropdown" in kind or "radio" in kind:
        choices = props.get("choices") or []
        if choices:
            first = choices[0]
            return first[0] if isinstance(first, (list, tuple)) else first
        return None
    if "slider" in kind or "number" in kind:
        return props.get("minimum", props.get("minimum_value", 0))
    if any(x in kind for x in ("textbox", "text", "markdown")):
        return ""
    # Gradio file/image inputs accept null when no file is supplied.
    return None

def _adapt_gradio_inputs(base_data, config, dependency, api_mode="wrapper", run_values=None):
    """Build positional Gradio payloads using the live Space component schema."""
    components = {item.get("id"): item for item in config.get("components", []) if isinstance(item, dict)}
    inputs = dependency.get("inputs") or []
    if api_mode == "run":
        # Values follow the full public /run signature (50 parameters).
        # Any additional config-only input is filled from its live component default.
        if not isinstance(run_values, list) or len(run_values) != 50:
            raise RuntimeError("Для нового Space не подготовлены все 50 значений /run.")
        if len(inputs) < len(run_values):
            raise RuntimeError(
                f"Схема /run изменилась: API описывает {len(run_values)} входов, "
                f"а Space config содержит {len(inputs)}."
            )
        result = list(run_values)
        for component_id in inputs[len(run_values):]:
            result.append(_default_for_gradio_component(components.get(component_id, {})))
        return result, _supported_huggi_fields(dependency, components, api_mode="run")

    values_by_key = {
        "mode": base_data[0], "prompt": base_data[1], "edit_prompt": base_data[2],
        "image": base_data[3], "image2": base_data[4], "width": base_data[5],
        "height": base_data[6], "megapixels": base_data[7], "grounding_resolution": base_data[8],
        "reference_strength": base_data[9], "reference_strength_2": base_data[10],
        "steps": base_data[11], "guidance": base_data[12], "sampler": base_data[13],
        "scheduler": base_data[14], "seed": base_data[15], "randomize_seed": base_data[16],
        "gen_budget": base_data[17], "base_model": base_data[18], "custom_base_repo": base_data[19],
        "custom_base_filename": base_data[20], "custom_base_revision": base_data[21],
        "loras": base_data[22], "num_images": base_data[23], "gallery": base_data[24],
    }
    for index, value in enumerate(base_data[25:]):
        values_by_key["lora_slider_" + str(index + 1)] = value

    result = []
    supported = set()
    prompt_position = _first_text_input_position(dependency, components)
    for position, component_id in enumerate(inputs):
        component = components.get(component_id, {})
        key = _huggi_key_for_component(component)
        if key is None and position == prompt_position:
            key = "prompt"
        if key:
            supported.add(key)
            value = values_by_key.get(key)
        elif len(inputs) == len(base_data):
            value = base_data[position]
        else:
            value = _default_for_gradio_component(component)
        result.append(value)
    return result, supported

def _inspect_generation_space(base: str, api_mode: str = "wrapper"):
    import json
    import urllib.request

    request = urllib.request.Request(
        base + "/config",
        headers={"Accept": "application/json", "User-Agent": "Huggi-Agent/0.2"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            config = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Не удалось открыть Space ({type(exc).__name__})") from None
    dependencies = config.get("dependencies", [])
    if api_mode == "run":
        # The full generator is /run. /preview is only a separate lightweight endpoint.
        dep = next(
            (item for item in dependencies if str(item.get("api_name") or "").strip("/").lower() == "run"),
            None,
        )
        if dep is None:
            raise HTTPException(status_code=422, detail="В новом Space не найден полноценный endpoint /run")
        input_count = len(dep.get("inputs") or [])
        components = {item.get("id"): item for item in config.get("components", []) if isinstance(item, dict)}
        supported = _supported_huggi_fields(dep, components, api_mode="run")
        base_model_choices = []
        for component in components.values():
            props = component.get("props") or {}
            metadata = _normalise_param_name(_component_metadata(component))
            if "base model" in metadata or "checkpoint" in metadata:
                choices = props.get("choices") or []
                if choices:
                    base_model_choices = choices
                    break
        if "prompt" not in supported:
            raise HTTPException(status_code=422, detail="Endpoint /preview найден, но не удалось определить поле prompt по схеме Space")
        return {
            "ok": True, "space_url": base, "api_name": dep.get("api_name"),
            "fn_index": dep.get("id"), "input_count": input_count,
            "compatible": True, "api_mode": "run",
            "supported_fields": sorted(supported),
            "base_model_choices": base_model_choices,
            "unsupported_fields": sorted(set(_HUGGI_FIELD_KEYS) - supported),
            "notice": f"Схема /run прочитана динамически: {input_count} входов. Встроенные LoRA скрыты; пользовательские LoRA Huggi передаются отдельной таблицей.",
        }
    dep = next(
        (item for item in dependencies if "generate_wrapper" in str(item.get("api_name") or "").lower()),
        None,
    )
    if dep is None:
        raise HTTPException(status_code=422, detail="Space доступен, но в нём не найден совместимый endpoint generate_wrapper")
    input_count = len(dep.get("inputs") or [])
    components = {item.get("id"): item for item in config.get("components", []) if isinstance(item, dict)}
    supported = _supported_huggi_fields(dep, components)
    return {
        "ok": True, "space_url": base, "api_name": dep.get("api_name"),
        "fn_index": dep.get("id"), "input_count": input_count,
        "compatible": True, "api_mode": "wrapper",
        "supported_fields": sorted(supported),
        "unsupported_fields": sorted(set(_HUGGI_FIELD_KEYS) - supported),
    }


class SpaceInspectRequest(BaseModel):
    url: str
    api_mode: str = "wrapper"


@app.post("/api/spaces/inspect")
def inspect_generation_space(payload: SpaceInspectRequest, x_huggi_key: Optional[str] = Header(default=None)):
    require_app_key(x_huggi_key)
    if payload.api_mode not in ("wrapper", "run"):
        raise HTTPException(status_code=400, detail="Неизвестный режим Space")
    base = _resolve_space_base(payload.url)
    return _inspect_generation_space(base, payload.api_mode)



def _fetch_gemini_models(api_key: str):
    """Return models available to this exact Gemini API key that support text generation."""
    import json
    import urllib.error
    import urllib.parse
    import urllib.request

    models = []
    page_token = None
    try:
        for _ in range(10):
            params = {"pageSize": "1000"}
            if page_token:
                params["pageToken"] = page_token
            url = "https://generativelanguage.googleapis.com/v1beta/models?" + urllib.parse.urlencode(params)
            request = urllib.request.Request(url, headers={"x-goog-api-key": api_key}, method="GET")
            with urllib.request.urlopen(request, timeout=30) as response:
                result = json.loads(response.read().decode("utf-8"))
            for item in result.get("models", []):
                name = item.get("name", "")
                methods = item.get("supportedGenerationMethods", [])
                if name.startswith("models/") and "generateContent" in methods:
                    model_id = name.split("/", 1)[1]
                    models.append({"id": model_id, "name": item.get("displayName") or model_id, "description": item.get("description", "")})
            page_token = result.get("nextPageToken")
            if not page_token:
                break
        return sorted(models, key=lambda item: item["name"].lower())
    except urllib.error.HTTPError as exc:
        try:
            detail = json.loads(exc.read().decode("utf-8", errors="replace")).get("error", {}).get("message", "Gemini API отклонил запрос.")
        except Exception:
            detail = "Gemini API отклонил запрос."
        raise HTTPException(status_code=502, detail=f"Не удалось получить список моделей Gemini: {detail[:350]}") from None
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ошибка списка моделей Gemini ({type(exc).__name__}).") from None


@app.get("/api/chat/models")
def gemini_chat_models(x_huggi_key: Optional[str] = Header(default=None)):
    """List only models exposed by the configured API key for generateContent."""
    require_app_key(x_huggi_key)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="Gemini ещё не подключён: добавь GEMINI_API_KEY в переменные Render.")
    return {"ok": True, "models": _fetch_gemini_models(api_key)}


class ChatRequest(BaseModel):
    message: str
    history: list[dict] = []
    model: Optional[str] = None


@app.post("/api/chat")
def gemini_chat(payload: ChatRequest, x_huggi_key: Optional[str] = Header(default=None)):
    """Secure server-side Gemini chat; the Google API key never reaches the app."""
    import json
    import urllib.error
    import urllib.request

    require_app_key(x_huggi_key)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="Gemini ещё не подключён: добавь GEMINI_API_KEY в переменные Render.")
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Напиши сообщение.")
    if len(message) > 8000:
        raise HTTPException(status_code=400, detail="Сообщение слишком длинное (максимум 8000 символов).")

    available = _fetch_gemini_models(api_key)
    requested_model = (payload.model or "gemini-3.5-flash-lite").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", requested_model):
        raise HTTPException(status_code=400, detail="Некорректный идентификатор модели Gemini.")
    if requested_model not in {item["id"] for item in available}:
        raise HTTPException(status_code=400, detail="Эта модель не найдена в списке моделей твоего API-ключа или не поддерживает generateContent. Обнови список моделей в чате.")

    contents = []
    for item in payload.history[-20:]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        text = item.get("text")
        if role not in ("user", "model") or not isinstance(text, str) or not text.strip():
            continue
        contents.append({"role": role, "parts": [{"text": text[:8000]}]})
    contents.append({"role": "user", "parts": [{"text": message}]})

    request_body = {"contents": contents, "generationConfig": {"temperature": 0.7, "maxOutputTokens": 2048}}
    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{requested_model}:generateContent",
        data=json.dumps(request_body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            result = json.loads(response.read().decode("utf-8"))
        parts = result.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        answer = "\n".join(part.get("text", "") for part in parts if isinstance(part, dict) and part.get("text"))
        if not answer.strip():
            raise HTTPException(status_code=502, detail="Gemini не вернул текстовый ответ. Попробуй ещё раз.")
        return {"ok": True, "reply": answer, "model": requested_model}
    except urllib.error.HTTPError as exc:
        try:
            error_body = json.loads(exc.read().decode("utf-8", errors="replace"))
            message = error_body.get("error", {}).get("message", "Ошибка Gemini API")
        except Exception:
            message = "Gemini API отклонил запрос."
        raise HTTPException(status_code=502, detail=f"Gemini API: {message[:500]}") from None
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Не удалось связаться с Gemini ({type(exc).__name__}).") from None


class GenerateRequest(BaseModel):
    prompt: str
    width: int = 1024
    height: int = 1024
    steps: int = 8
    guidance: float = 1.0
    sampler: str = "euler"
    scheduler: str = "beta"
    seed: Optional[int] = 2
    randomize_seed: bool = False
    gen_budget: int = 0
    loras: list[dict] = []
    space_url: Optional[str] = None
    space_mode: str = "wrapper"
    mode: str = "text2image"
    edit_prompt: str = ""
    context: str = ""
    megapixels: float = 1.4
    shot: str = ""
    camera: str = ""
    lighting: str = ""
    lens: str = ""
    skin_texture: str = ""
    auto_trigger_words: bool = True
    variables: str = ""
    base_model: str = "Serendipity-V3-Fp8.safetensors"



def _read_zero_gpu_quota(token: str):
    """Read the account-level ZeroGPU quota. Return None if this token cannot read billing usage."""
    import json
    import urllib.request
    request = urllib.request.Request(
        "https://huggingface.co/api/spaces/zero-gpu/quota",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json",
            "User-Agent": "Huggi-Agent/0.2",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.loads(response.read().decode("utf-8"))
        remaining = data.get("current", data.get("remaining"))
        return {
            "base": data.get("base"),
            "remaining": remaining,
            "resets_at": data.get("resetsAt", data.get("resets_at")),
            "overquota_used": data.get("overquotaUsed", data.get("overquota_used")),
        }
    except Exception:
        return None


def _generate_image_impl(payload: GenerateRequest, x_huggi_key: Optional[str] = None, progress_callback=None):
    """Route legacy wrapper and the full SeanO12138 /run payload through Gradio's authenticated queue."""
    import base64
    import json
    import time
    import urllib.error
    import urllib.parse
    import urllib.request
    import uuid

    require_app_key(x_huggi_key)
    active_account = _get_active_generator_account()
    if active_account is None:
        with _accounts_db_connection() as conn:
            saved_count = conn.execute("SELECT COUNT(*) AS n FROM generator_accounts").fetchone()["n"]
        if saved_count:
            raise HTTPException(status_code=503, detail="Все аккаунты генерации заблокированы из-за исчерпанной квоты. После восстановления платной квоты разблокируйте аккаунт.")
    token = active_account["token"] if active_account else os.getenv("HF_GENERATOR_TOKEN")
    if not token:
        raise HTTPException(status_code=503, detail="Generator account token is not configured")

    prompt = payload.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="Введите описание изображения")
    if len(prompt) > 2000:
        raise HTTPException(status_code=400, detail="Промпт слишком длинный")
    if payload.steps < 4 or payload.steps > 40:
        raise HTTPException(status_code=400, detail="Steps должен быть от 4 до 40")
    max_dimension = 2048 if payload.space_mode == "run" else 1536
    if not 512 <= payload.width <= max_dimension or not 512 <= payload.height <= max_dimension:
        raise HTTPException(status_code=400, detail=f"Ширина и высота должны быть от 512 до {max_dimension} px")
    if payload.width % 64 or payload.height % 64:
        raise HTTPException(status_code=400, detail="Ширина и высота должны быть кратны 64 px")
    if not 1.0 <= float(payload.guidance) <= 5.0:
        raise HTTPException(status_code=400, detail="CFG должен быть от 1.0 до 5.0")
    samplers = {"euler", "euler_ancestral", "euler_a", "dpmpp_2m", "dpmpp_2m_sde", "dpmpp_sde", "heun", "lms"}
    schedulers = {"beta", "normal", "karras", "exponential", "sgm_uniform", "simple"}
    if payload.sampler not in samplers:
        raise HTTPException(status_code=400, detail="Неподдерживаемый sampler")
    if payload.scheduler not in schedulers:
        raise HTTPException(status_code=400, detail="Неподдерживаемый scheduler")
    if payload.gen_budget < 0 or payload.gen_budget > 300 or payload.gen_budget % 10:
        raise HTTPException(status_code=400, detail="GPU budget должен быть от 0 до 300 с шагом 10")
    if payload.space_mode == "run" and not 0.25 <= float(payload.megapixels) <= 4.0:
        raise HTTPException(status_code=400, detail="Целевой размер должен быть от 0.25 до 4.0 мегапикселей")
    allowed_checkpoints = {
        "gonzalomoKrea2_v40.safetensors", "pornmasterKrea2_v2TurboInt8.safetensors",
        "diffusion_models/krea2_turbo_bf16.safetensors", "diffusion_models/krea2_turbo_fp8_scaled.safetensors",
        "musebystableyogi_v35fp8extended.safetensors", "Krea2_turbo_NSFW_RMX_bf16_v1.safetensors",
        "Serendipity-V3-Fp8.safetensors", "Solstice-V2-Fp8.safetensors", "Soliloquy-V2-Fp8.safetensors",
        "Ronin-V1-Fp8-UNET.safetensors", "moodyKrea2MixUncensoredV8SEGoes_v80_int8.safetensors",
        "moodyCutieMixFreeKrea2_v60_int8.safetensors", "moodyAmateurMixFreeKrea2_5ProsumerShots_int8.safetensors",
    }
    if payload.space_mode == "run" and payload.base_model not in allowed_checkpoints:
        raise HTTPException(status_code=400, detail="Выбран неизвестный checkpoint")
    width, height = int(payload.width), int(payload.height)
    if payload.seed is not None and not 0 <= int(payload.seed) <= 4294967295:
        raise HTTPException(status_code=400, detail="Seed должен быть от 0 до 4294967295")
    seed = int(payload.seed) if payload.seed is not None else 2
    randomize = bool(payload.randomize_seed) or payload.seed is None

    if payload.space_mode not in ("wrapper", "run"):
        raise HTTPException(status_code=400, detail="Неизвестный режим Space")
    lora_rows = []
    for item in payload.loras[:20]:
        repo_id = str(item.get("repo_id", "")).strip()
        filename = str(item.get("filename", "")).strip()
        revision = str(item.get("revision") or "main").strip()
        try:
            weight = float(item.get("weight", 0.8))
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="Некорректная сила LoRA")
        if not repo_id or "/" not in repo_id or not filename.lower().endswith((".safetensors", ".bin", ".pt", ".ckpt")):
            raise HTTPException(status_code=400, detail="Некорректная ссылка на LoRA")
        if not -3.0 <= weight <= 3.0:
            raise HTTPException(status_code=400, detail="Сила LoRA должна быть от -3 до 3")
        lora_rows.append([repo_id, filename, revision, weight])

    # The 43 positional values below follow the live /_generate_wrapper schema.
    data = [
        "text2image",                         # 0 mode
        prompt,                               # 1 prompt
        "",                                   # 2 edit instruction
        None,                                 # 3 primary image
        None,                                 # 4 optional second image
        width,                                # 5 width
        height,                               # 6 height
        1.4,                                  # 7 target megapixels
        768,                                  # 8 grounding resolution
        1.0,                                  # 9 primary reference strength
        1.0,                                  # 10 second reference strength
        payload.steps,                       # 11 steps
        float(payload.guidance),             # 12 CFG
        payload.sampler,                     # 13 sampler
        payload.scheduler,                   # 14 scheduler
        seed,                                 # 15 seed
        randomize,                            # 16 randomize seed
        payload.gen_budget,                   # 17 GPU budget (0 = automatic)
        "pornmasterKrea2_v2TurboInt8.safetensors", # 18 base checkpoint
        "",                                   # 19 custom base repo
        "",                                   # 20 custom base filename
        "",                                   # 21 custom base revision
        {"headers": ["repo_id", "filename", "revision", "weight"], "data": lora_rows, "metadata": None}, # 22 custom LoRAs
        1,                                    # 23 images per run (Space compatibility)
        [],                                   # 24 output gallery state
    ]
    data.extend([0.0] * 18)                   # 25..42 catalog LoRA sliders

    base = _resolve_space_base(payload.space_url)
    headers = {
        "X-HF-Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
        "User-Agent": "Huggi-Agent/0.2",
    }
    session_hash = uuid.uuid4().hex

    def request_json(path, body=None, timeout=45):
        raw = None if body is None else json.dumps(body).encode("utf-8")
        req = urllib.request.Request(base + path, data=raw, headers=headers, method="GET" if body is None else "POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                body = exc.read().decode("utf-8", errors="replace")[:2000]
            except Exception:
                body = ""
            raise RuntimeError(f"Krea 2 returned HTTP {exc.code}: {body}") from None
        except Exception as exc:
            raise RuntimeError(f"Krea 2 request failed ({type(exc).__name__})") from None

    try:
        # Resolve the generation function from the live Space config instead of
        # assuming its old fn_index. Refuse to send positional inputs if the
        # upstream signature has changed; this prevents silently mis-mapped controls.
        live_config = request_json("/config")
        dependencies = live_config.get("dependencies", [])
        target_endpoint = "run" if payload.space_mode == "run" else "generate_wrapper"
        generation_dependency = next(
            (
                dep for dep in dependencies
                if str(dep.get("api_name") or "").strip("/").lower() == target_endpoint
            ),
            None,
        )
        if generation_dependency is None:
            available = [
                str(dep.get("api_name"))
                for dep in dependencies
                if dep.get("api_name")
            ]
            raise RuntimeError(
                f"В выбранном Space не найден endpoint {target_endpoint}. "
                "Доступные endpoints: " + ", ".join(available[:30])
            )
        fn_index = generation_dependency.get("id")
        if not isinstance(fn_index, int):
            raise RuntimeError("Space returned an invalid generation function ID")
        if payload.space_mode == "run":
            if payload.mode not in ("text2image", "edit"):
                raise RuntimeError("Неизвестный режим /run.")
            if payload.mode == "edit":
                raise RuntimeError("Режим Edit пока недоступен: сначала добавим безопасную передачу исходного изображения.")
            dataframe = {
                "headers": ["repo_id", "filename", "revision", "weight"],
                "data": lora_rows,
                "metadata": None,
            }
            run_values = [
                payload.mode, prompt, payload.edit_prompt or "", None, None,
                width, height, float(payload.megapixels), 768, 1.0, 1.0,
                payload.steps, float(payload.guidance), payload.sampler, payload.scheduler,
                seed, randomize, payload.gen_budget,
                payload.base_model or "Serendipity-V3-Fp8.safetensors", "", "", "", dataframe,
            ]
            run_values.extend([0.0] * 18)  # Space-private LoRA sliders are deliberately hidden.
            run_values.extend([
                payload.context or "", payload.shot or "", payload.camera or "",
                payload.lighting or "", payload.lens or "", payload.skin_texture or "",
                bool(payload.auto_trigger_words), payload.variables or "", None,
            ])
            data, supported_fields = _adapt_gradio_inputs(
                data, live_config, generation_dependency, api_mode="run", run_values=run_values
            )
        else:
            data, supported_fields = _adapt_gradio_inputs(data, live_config, generation_dependency)
        if not data:
            raise RuntimeError("В выбранном Space нет входных параметров для генерации.")
        if "prompt" not in supported_fields:
            raise RuntimeError("В Space не удалось определить поле prompt; генерация остановлена, чтобы не отправить промпт не в тот параметр.")
        joined = request_json("/gradio_api/queue/join", {
            "data": data,
            "fn_index": fn_index,
            "session_hash": session_hash,
        })
        event_id = joined.get("event_id")
        if not event_id:
            raise RuntimeError("Krea 2 did not return a queue event ID")

        stream_url = base + "/gradio_api/queue/data?" + urllib.parse.urlencode({"session_hash": session_hash})
        stream_headers = dict(headers)
        stream_headers["Accept"] = "text/event-stream"
        req = urllib.request.Request(stream_url, headers=stream_headers, method="GET")
        completed = None
        deadline = time.time() + 540
        with urllib.request.urlopen(req, timeout=550) as response:
            for raw_line in response:
                if time.time() > deadline:
                    raise RuntimeError("Истекло время ожидания генерации Krea 2")
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    event = json.loads(line[5:].strip())
                except Exception:
                    continue
                if event.get("event_id") not in (None, event_id):
                    continue
                message = event.get("msg")
                if message == "process_completed":
                    completed = event
                    if progress_callback:
                        progress_callback({"type": "status", "status": "Обработка результата…"})
                    break
                if message in ("process_error", "error"):
                    raise RuntimeError("Krea 2 upstream error: " + json.dumps(event, ensure_ascii=False)[:2000])
                if message == "close_stream":
                    break
                if progress_callback and message in ("process_starts", "process_generating"):
                    progress_callback({
                        "type": "status",
                        "status": "Krea 2: " + ("генерация изображения…" if message == "process_generating" else "подготовка…"),
                        "event": message,
                    })
                    # Some Gradio Spaces publish intermediate images in process_generating.
                    # Forward only image payloads actually present in that event.
                    preview_data = ((event.get("output") or {}).get("data") or [])
                    preview_entries = []
                    def find_preview_entries(value):
                        if isinstance(value, dict):
                            candidate = value.get("image") if isinstance(value.get("image"), dict) else value
                            if isinstance(candidate, dict) and (candidate.get("url") or candidate.get("path")):
                                preview_entries.append(candidate)
                                return
                            for child in value.values():
                                find_preview_entries(child)
                        elif isinstance(value, list):
                            for child in value:
                                find_preview_entries(child)
                    find_preview_entries(preview_data)
                    for preview in preview_entries[:2]:
                        preview_url = preview.get("url")
                        preview_path = preview.get("path")
                        if not preview_url and preview_path:
                            preview_url = base + "/gradio_api/file=" + urllib.parse.quote(str(preview_path), safe="/")
                        if preview_url and preview_url.startswith("/"):
                            preview_url = base + preview_url
                        if not preview_url or not preview_url.startswith(base + "/"):
                            continue
                        try:
                            preview_req = urllib.request.Request(preview_url, headers={
                                "X-HF-Authorization": f"Bearer {token}",
                                "User-Agent": "Huggi-Agent/0.2",
                            })
                            with urllib.request.urlopen(preview_req, timeout=30) as preview_response:
                                preview_type = preview_response.headers.get("Content-Type", "image/png").split(";")[0]
                                preview_bytes = preview_response.read(12 * 1024 * 1024 + 1)
                            if preview_type.startswith("image/") and len(preview_bytes) <= 12 * 1024 * 1024:
                                progress_callback({
                                    "type": "preview",
                                    "data_url": "data:" + preview_type + ";base64," + base64.b64encode(preview_bytes).decode("ascii"),
                                    "name": preview.get("orig_name") or "huggi-preview.png",
                                })
                        except Exception:
                            # Preview delivery is best-effort; it must never fail generation.
                            pass

        if not completed:
            raise RuntimeError("Krea 2 завершила соединение без результата")
        if completed.get("success") is False:
            detail = completed.get("output") or completed.get("error") or completed
            raise RuntimeError("Krea 2 generation error: " + json.dumps(detail, ensure_ascii=False)[:2000])

        raw_output = completed.get("output") or {}
        if isinstance(raw_output, dict):
            output_data = raw_output.get("data") or []
        elif isinstance(raw_output, list):
            output_data = raw_output
        else:
            output_data = []

        components_by_id = {
            item.get("id"): item
            for item in (live_config.get("components") or [])
            if isinstance(item, dict)
        } if payload.space_mode == "run" else {}

        # The Space may report an upstream failure in its HTML status output
        # while Gradio marks the queue event as completed. Surface that reason
        # directly instead of misreporting it as a missing image.
        if payload.space_mode == "run":
            for output_index, component_id in enumerate(generation_dependency.get("outputs") or []):
                component = components_by_id.get(component_id) or {}
                if str(component.get("type") or "").lower() != "html" or output_index >= len(output_data):
                    continue
                html_value = output_data[output_index]
                if not isinstance(html_value, str):
                    continue
                plain_status = re.sub(r"<[^>]+>", " ", html_value)
                plain_status = re.sub(r"\\s+", " ", plain_status).strip()
                if "ZeroGPU" in plain_status and ("配额不足" in plain_status or "quota" in plain_status.lower()):
                    raise RuntimeError(
                        "У Space Krea 2 закончилась квота ZeroGPU. "
                        + plain_status[:900]
                    )

        def collect_image_entries(value, found):
            if isinstance(value, dict):
                candidate = value.get("image") if isinstance(value.get("image"), dict) else value
                if isinstance(candidate, dict) and (candidate.get("url") or candidate.get("path")):
                    found.append((value, candidate))
                    return
                for child in value.values():
                    collect_image_entries(child, found)
            elif isinstance(value, list):
                for child in value:
                    collect_image_entries(child, found)
            elif isinstance(value, str):
                # Some Gradio components serialize a file as a bare URL/path.
                lower = value.lower().split("?", 1)[0]
                if value.startswith(("http://", "https://", "/")) and (
                    "/gradio_api/file=" in value or lower.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif"))
                ):
                    found.append(({}, {"url": value} if value.startswith(("http://", "https://")) else {"path": value}))

        # Prefer the declared Image output. If the Space changed its output
        # serialization, retain a precise diagnostic rather than silently using
        # Gallery/history images as the final generation result.
        image_output_data = output_data
        image_output_index = None
        image_output_component = None
        output_debug = []
        if payload.space_mode == "run":
            output_ids = generation_dependency.get("outputs") or []
            for output_index, component_id in enumerate(output_ids):
                component = components_by_id.get(component_id) or {}
                component_type = str(component.get("type") or "").lower()
                output_value = output_data[output_index] if output_index < len(output_data) else None
                output_debug.append({
                    "index": output_index,
                    "component_id": component_id,
                    "component_type": component_type or "unknown",
                    "data_type": type(output_value).__name__,
                    "data_keys": list(output_value.keys())[:12] if isinstance(output_value, dict) else None,
                    "data_length": len(output_value) if isinstance(output_value, (list, str)) else None,
                })
                if image_output_index is None and component_type == "image":
                    image_output_index = output_index
                    image_output_component = component_id
            if image_output_index is None or image_output_index >= len(output_data):
                raise RuntimeError(
                    "Не удалось определить основной Image-выход Space. "
                    + json.dumps({"declared_outputs": output_debug, "returned_data_count": len(output_data)}, ensure_ascii=False)[:1600]
                )
            image_output_data = [output_data[image_output_index]]

        found_images = []
        collect_image_entries(image_output_data, found_images)

        # Some custom Gradio Spaces publish the generated file through their
        # HTML status/output component while returning gr.update() for Image.
        # Inspect only declared HTML outputs as a secondary source; do not use
        # Gallery/history outputs as a fallback.
        html_output_samples = []
        if payload.space_mode == "run":
            for output_index, component_id in enumerate(generation_dependency.get("outputs") or []):
                component = components_by_id.get(component_id) or {}
                if str(component.get("type") or "").lower() != "html" or output_index >= len(output_data):
                    continue
                html_value = output_data[output_index]
                if not isinstance(html_value, str):
                    continue
                html_output_samples.append({
                    "index": output_index,
                    "component_id": component_id,
                    "html": html_value[:1400],
                })
                for match in re.findall(
                    r'''(?:src|href)\s*=\s*["']([^"']+)["']''',
                    html_value,
                    flags=re.IGNORECASE,
                ):
                    candidate_url = match.replace("&amp;", "&")
                    lower_url = candidate_url.lower().split("?", 1)[0]
                    if (
                        candidate_url.startswith(("http://", "https://", "/"))
                        and (
                            "/gradio_api/file=" in candidate_url
                            or lower_url.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif"))
                        )
                    ):
                        found_images.append(({"source": "html_output"}, {
                            "url": candidate_url
                        } if candidate_url.startswith(("http://", "https://")) else {
                            "path": candidate_url
                        }))
        images = []
        seen_sources = set()
        for entry, image_data in found_images:
            image_url = image_data.get("url")
            image_path = image_data.get("path")
            source = image_url
            if not source and image_path:
                source = base + "/gradio_api/file=" + urllib.parse.quote(str(image_path), safe="/")
            if not source:
                continue
            if source in seen_sources:
                continue
            seen_sources.add(source)
            if source.startswith("/"):
                source = base + source
            if not source.startswith(base + "/"):
                raise RuntimeError("Krea 2 returned an unexpected image location")
            image_req = urllib.request.Request(source, headers={
                "X-HF-Authorization": f"Bearer {token}",
                "User-Agent": "Huggi-Agent/0.2",
            })
            with urllib.request.urlopen(image_req, timeout=90) as image_response:
                content_type = image_response.headers.get("Content-Type", "image/png").split(";")[0]
                if not content_type.startswith("image/"):
                    raise RuntimeError("Krea 2 returned a non-image result")
                raw_image = image_response.read()
            if len(raw_image) > 12 * 1024 * 1024:
                raise RuntimeError("Generated image is larger than the 12 MB response limit")
            images.append({
                "name": (image_data.get("orig_name") or "huggi-result.png"),
                "mime_type": content_type,
                "data_url": "data:" + content_type + ";base64," + base64.b64encode(raw_image).decode("ascii"),
                "caption": entry.get("caption") if isinstance(entry, dict) else None,
            })
        if not images:
            diagnostic = {
                "selected_image_output_index": image_output_index,
                "selected_image_component_id": image_output_component,
                "returned_data_count": len(output_data),
                "outputs": output_debug,
                "selected_output_sample": str(image_output_data)[:1200],
                "html_outputs": html_output_samples,
            }
            raise RuntimeError(
                "Krea 2 completed but returned no downloadable images. "
                + json.dumps(diagnostic, ensure_ascii=False)[:2600]
            )
        if active_account:
            _record_successful_generation(active_account["id"])
        quota_after = _read_zero_gpu_quota(token)
        quota_spent = None
        if quota_before and quota_after:
            before_remaining = quota_before.get("remaining")
            after_remaining = quota_after.get("remaining")
            if isinstance(before_remaining, (int, float)) and isinstance(after_remaining, (int, float)):
                quota_spent = max(0, before_remaining - after_remaining)
        generation_metadata = {
            "space_mode": payload.space_mode,
            "account": {
                "id": active_account.get("id") if active_account else None,
                "label": active_account.get("label") if active_account else "HF_GENERATOR_TOKEN",
                "username": active_account.get("hf_username") if active_account else None,
            },
            "quota": {
                "before": quota_before,
                "after": quota_after,
                "spent": quota_spent,
                "unit": "GPU-seconds",
                "note": None if quota_spent is not None else "Не удалось получить оба снимка квоты. Проверь разрешение Billing → Read billing usage and payment method status.",
            },
            "parameters": {
                "width": width,
                "height": height,
                "resolution": f"{width}×{height}",
                "steps": payload.steps,
                "cfg": float(payload.guidance),
                "sampler": payload.sampler,
                "scheduler": payload.scheduler,
                "seed": seed,
                "random_seed": randomize,
                "gpu_budget": payload.gen_budget,
                "space_mode": payload.space_mode,
                "base_model": payload.base_model if payload.space_mode == "run" else "pornmasterKrea2_v2TurboInt8.safetensors",
                "megapixels": float(payload.megapixels) if payload.space_mode == "run" else 1.4,
                "loras": lora_rows,
                "context": payload.context if payload.space_mode == "run" else "",
                "shot": payload.shot if payload.space_mode == "run" else "",
                "camera": payload.camera if payload.space_mode == "run" else "",
                "lighting": payload.lighting if payload.space_mode == "run" else "",
                "lens": payload.lens if payload.space_mode == "run" else "",
                "skin_texture": payload.skin_texture if payload.space_mode == "run" else "",
            },
        }
        for image in images:
            image["metadata"] = generation_metadata
        return {
            "ok": True,
            "images": images,
            "metadata": generation_metadata,
            "status": "Готово",
            "seed": seed,
        }
    except HTTPException:
        raise
    except Exception as exc:
        if active_account and _is_quota_exhaustion_error(exc):
            _mark_generator_quota_exhausted(active_account["id"])
            return generate_image(payload, x_huggi_key)
        raise HTTPException(status_code=502, detail=f"Ошибка генерации Krea 2: {str(exc)}") from None


@app.post("/api/generate")
def generate_image(payload: GenerateRequest, x_huggi_key: Optional[str] = Header(default=None)):
    return _generate_image_impl(payload, x_huggi_key)


@app.post("/api/generate/stream")
def generate_image_stream(payload: GenerateRequest, x_huggi_key: Optional[str] = Header(default=None)):
    """SSE wrapper for live status and any intermediate images exposed by the Space."""
    import json
    import queue
    import threading

    require_app_key(x_huggi_key)
    if payload.space_mode != "run":
        raise HTTPException(status_code=400, detail="Потоковый просмотр доступен для нового API /run.")

    updates = queue.Queue()
    sentinel = object()

    def publish(update):
        updates.put(update)

    def worker():
        try:
            result = _generate_image_impl(payload, x_huggi_key, progress_callback=publish)
            publish({"type": "done", "result": result})
        except HTTPException as exc:
            publish({"type": "error", "error": str(exc.detail)})
        except Exception as exc:
            publish({"type": "error", "error": str(exc)})
        finally:
            updates.put(sentinel)

    def event_stream():
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        yield "data: " + json.dumps({"type": "status", "status": "Подключаемся к Krea 2…"}, ensure_ascii=False) + "\n\n"
        while True:
            item = updates.get()
            if item is sentinel:
                break
            yield "data: " + json.dumps(item, ensure_ascii=False) + "\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/agent/status")
def agent_status():
    return {
        "agent": "ready" if os.getenv("HUGGI_API_KEY") else "setup_required",
        "library_account_configured": bool(os.getenv("HF_LIBRARY_TOKEN")),
        "generator_account_configured": bool(_get_generator_token()),
        "generator_space_configured": bool(os.getenv("HF_GENERATOR_SPACE")),
    }


@app.get("/api/loras")
def list_loras(x_huggi_key: Optional[str] = Header(default=None)):
    """Load LoRA files from the dedicated Hugging Face library repository."""
    require_app_key(x_huggi_key)
    # The configured LoRA repository is public, so a library token is optional.
    # This avoids making public LoRA discovery depend on a separately configured secret.
    token = os.getenv("HF_LIBRARY_TOKEN") or None

    repo_id = "Asyioni/1"
    revision = "main"
    try:
        # If a configured library token is expired or invalid, retry the public
        # repository anonymously. This prevents a stale optional token from
        # blocking access to a public LoRA library.
        try:
            info = HfApi(token=token).model_info(
                repo_id, revision=revision, files_metadata=False
            )
        except Exception:
            if not token:
                raise
            info = HfApi(token=None).model_info(
                repo_id, revision=revision, files_metadata=False
            )
        siblings = getattr(info, "siblings", None) or []
        files = [item.rfilename for item in siblings if getattr(item, "rfilename", None)]
        weight_files = [
            name for name in files
            if name.lower().endswith((".safetensors", ".bin", ".pt", ".ckpt"))
        ]
        if not weight_files:
            raise RuntimeError("The configured LoRA repository contains no supported weight files")
        result = {
            "id": info.id,
            "name": info.id.split("/", 1)[-1],
            "url": f"https://huggingface.co/{info.id}/tree/{revision}",
            "revision": revision,
            "files": [
                {
                    "filename": name,
                    "download_url": hf_hub_url(repo_id=info.id, filename=name, revision=revision),
                }
                for name in weight_files
            ],
            "tags": [str(tag) for tag in (getattr(info, "tags", None) or [])],
            "last_modified": info.last_modified.isoformat() if info.last_modified else None,
        }
        return {"account": repo_id, "count": len(weight_files), "loras": [result]}
    except HTTPException:
        raise
    except Exception as exc:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
        response_text = getattr(response, "text", None)
        diagnostic = f"Could not read LoRA library {repo_id} ({type(exc).__name__})"
        if status_code:
            diagnostic += f"; Hugging Face HTTP {status_code}"
        if response_text:
            diagnostic += f": {str(response_text)[:300]}"
        raise HTTPException(status_code=502, detail=diagnostic)


class LoraLinkRequest(BaseModel):
    url: str


@app.post("/api/loras/resolve")
def resolve_lora_link(payload: LoraLinkRequest, x_huggi_key: Optional[str] = Header(default=None)):
    """Resolve one explicit Hugging Face model/file URL, including repositories outside the library account."""
    require_app_key(x_huggi_key)
    raw = payload.url.strip()
    match = re.fullmatch(
        r"(?:https?://)?(?:www\.)?huggingface\.co/([^/]+)/([^/]+)/(?:blob|resolve)/([^/]+)/(.+?)/?",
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



class GeneratorAccountCreate(BaseModel):
    label: str
    token: str


@app.get("/api/admin/generator-accounts/zero-gpu-quota")
def generator_accounts_zero_gpu_quota(x_huggi_key: Optional[str] = Header(default=None)):
    """Read ZeroGPU quota separately for every saved HF generator account."""
    import json
    import urllib.error
    import urllib.request

    require_app_key(x_huggi_key)
    try:
        _ensure_accounts_table()
        with _accounts_db_connection() as conn:
            rows = conn.execute(
                "SELECT id, label, hf_username, token_ciphertext FROM generator_accounts ORDER BY id"
            ).fetchall()
        cipher = _token_cipher()
        results = []
        for row in rows:
            item = {"id": row["id"], "label": row["label"], "hf_username": row["hf_username"]}
            try:
                token = cipher.decrypt(row["token_ciphertext"].encode("ascii")).decode("utf-8")
                request = urllib.request.Request(
                    "https://huggingface.co/api/spaces/zero-gpu/quota",
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/json",
                        "User-Agent": "Huggi-Agent/0.2",
                    },
                    method="GET",
                )
                with urllib.request.urlopen(request, timeout=15) as response:
                    quota = json.loads(response.read().decode("utf-8"))
                item.update({
                    "ok": True,
                    "base": quota.get("base"),
                    "remaining": quota.get("current", quota.get("remaining")),
                    "resets_at": quota.get("resetsAt", quota.get("resets_at")),
                    "overquota_used": quota.get("overquotaUsed", quota.get("overquota_used")),
                })
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    message = "У токена нет разрешения Billing → Read billing usage and payment method status."
                else:
                    message = f"Hugging Face вернул HTTP {exc.code}."
                item.update({"ok": False, "error": message})
            except Exception as exc:
                item.update({"ok": False, "error": f"Не удалось получить квоту ({type(exc).__name__})."})
            results.append(item)
        return {"ok": True, "count": len(results), "accounts": results}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Не удалось проверить GPU-квоты ({type(exc).__name__})") from None


@app.post("/api/admin/generator-accounts")
def add_generator_account(payload: GeneratorAccountCreate, x_huggi_key: Optional[str] = Header(default=None)):
    """Validate and store an authorized HF token encrypted in PostgreSQL."""
    require_app_key(x_huggi_key)
    label = payload.label.strip()
    token = payload.token.strip()
    if not label or len(label) > 80:
        raise HTTPException(status_code=400, detail="Название должно содержать от 1 до 80 символов")
    if not token or len(token) > 4096:
        raise HTTPException(status_code=400, detail="Некорректный HF token")
    try:
        identity = HfApi(token=token).whoami()
        username = identity.get("name")
        if not username:
            raise RuntimeError("Hugging Face did not return an account name")
        encrypted = _token_cipher().encrypt(token.encode("utf-8")).decode("ascii")
        _ensure_accounts_table()
        with _accounts_db_connection() as conn:
            row = conn.execute(
                """INSERT INTO generator_accounts (label, hf_username, token_ciphertext)
                   VALUES (%s, %s, %s)
                   RETURNING id, label, hf_username, created_at""",
                (label, username, encrypted),
            ).fetchone()
        return {"ok": True, "account": row}
    except HTTPException:
        raise
    except Exception as exc:
        message = str(exc)
        if "unique" in message.lower() or "duplicate" in message.lower():
            raise HTTPException(status_code=409, detail="Аккаунт с таким названием уже существует") from None
        raise HTTPException(status_code=400, detail=f"Не удалось проверить или сохранить HF token ({type(exc).__name__})") from None


@app.get("/api/admin/generator-accounts")
def list_generator_accounts(x_huggi_key: Optional[str] = Header(default=None)):
    """List stored accounts without ever returning their tokens."""
    require_app_key(x_huggi_key)
    try:
        _ensure_accounts_table()
        with _accounts_db_connection() as conn:
            rows = conn.execute(
                """SELECT id, label, hf_username, successful_generations, quota_blocked, created_at, updated_at
                   FROM generator_accounts ORDER BY id"""
            ).fetchall()
        limit = _generation_limit()
        for row in rows:
            row["generation_limit"] = limit
            row["active"] = row["successful_generations"] < limit and not row["quota_blocked"]
        return {"ok": True, "count": len(rows), "generation_limit": limit, "accounts": rows}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Не удалось прочитать базу аккаунтов ({type(exc).__name__})") from None


@app.delete("/api/admin/generator-accounts/{account_id}")
def delete_generator_account(account_id: int, x_huggi_key: Optional[str] = Header(default=None)):
    """Delete one stored account and its encrypted token."""
    require_app_key(x_huggi_key)
    try:
        _ensure_accounts_table()
        with _accounts_db_connection() as conn:
            row = conn.execute(
                "DELETE FROM generator_accounts WHERE id = %s RETURNING id",
                (account_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Аккаунт не найден")
        return {"ok": True, "deleted_id": account_id}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Не удалось удалить аккаунт ({type(exc).__name__})") from None


@app.post("/api/admin/generator-accounts/{account_id}/unblock")
def unblock_generator_account(account_id: int, x_huggi_key: Optional[str] = Header(default=None)):
    require_app_key(x_huggi_key)
    try:
        _ensure_accounts_table()
        with _accounts_db_connection() as conn:
            row = conn.execute(
                """UPDATE generator_accounts SET quota_blocked = FALSE, quota_blocked_at = NULL,
                   successful_generations = 0, updated_at = NOW()
                   WHERE id = %s RETURNING id""",
                (account_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Аккаунт не найден")
        return {"ok": True, "account_id": account_id, "quota_blocked": False, "successful_generations": 0}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Не удалось разблокировать аккаунт ({type(exc).__name__})") from None


@app.post("/api/admin/generator-accounts/{account_id}/check")
def check_generator_account(account_id: int, x_huggi_key: Optional[str] = Header(default=None)):
    """Check that a stored authorized token still authenticates; do not expose it."""
    require_app_key(x_huggi_key)
    try:
        _ensure_accounts_table()
        with _accounts_db_connection() as conn:
            row = conn.execute(
                "SELECT token_ciphertext FROM generator_accounts WHERE id = %s",
                (account_id,),
            ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Аккаунт не найден")
        token = _token_cipher().decrypt(row["token_ciphertext"].encode("ascii")).decode("utf-8")
        identity = HfApi(token=token).whoami()
        return {"ok": True, "account_id": account_id, "hf_username": identity.get("name"), "authenticated": True}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Проверка аккаунта не прошла ({type(exc).__name__})") from None
