import os
import io
import re
import base64
import hashlib
import tempfile
import threading
import time
import wave
import json
import urllib.parse
import urllib.request
import urllib.error
import uuid
import ipaddress

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from functools import wraps

from flask import Flask, Response, g, jsonify, request, send_file, stream_with_context
from flask_cors import CORS
from dotenv import load_dotenv

load_dotenv()

from google import genai
from openai import OpenAI
from google.genai import types

from document_parser import extract_text
from image_processor import extract_image_text
from language_detector import detect_language

from rag import (
    chunk_text,
    retrieve_chunks,
    build_context
)

from pdf_generator import generate_pdf
from waf import inspect_request as waf_inspect_request


# ============================================================
# ENVIRONMENT
# ============================================================

# ============================================================
# API KEYS
# ============================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# OpenAI is disabled by default to avoid accidental paid API calls.
# Set ENABLE_OPENAI_FALLBACK=true only if you want to use it as a paid fallback.
ENABLE_OPENAI_FALLBACK = os.getenv("ENABLE_OPENAI_FALLBACK", "false").strip().lower() in {"1", "true", "yes", "on"}


if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. "
        "Please add it to your environment variables."
    )


# ============================================================
# GEMINI CLIENT
# ============================================================

# The Gemini call previously had NO timeout at all: HttpOptions.timeout
# defaults to None, and the SDK passes timeout=None to httpx, which
# disables the timeout entirely. Combined with the SDK's automatic
# retries (up to 5 attempts with exponential backoff on 429/5xx), a
# rate-limited or slow Gemini call could block for a minute or more
# before the chain ever reached Groq -- and a 10-MCQ + 5-short quiz is
# a long output, so slow first-provider calls were the whole wait.
# Bound it: fail fast to the next provider in the chain instead of waiting.
# (Groq now runs first with its own 18s timeout, so a slow Gemini call
#  no longer blocks the fast path; it only costs time when Groq already failed.)
# Env-overridable: GEMINI_TIMEOUT_MS (default 45000), GEMINI_RETRY_ATTEMPTS
# (default 2 = initial attempt + 1 retry). 45s still leaves room for a
# legitimately slow long generation and for audio transcription of a
# 55s chunk; the fallback keeps the app booting on older SDKs.
def _build_gemini_client():
    try:
        http_options = types.HttpOptions(
            timeout=int(os.getenv("GEMINI_TIMEOUT_MS", "30000")),
            retry_options=types.HttpRetryOptions(
                attempts=int(os.getenv("GEMINI_RETRY_ATTEMPTS", "1")),
            ),
        )
        return genai.Client(api_key=GEMINI_API_KEY, http_options=http_options)
    except Exception as error:
        print(f"[Providers] Gemini HttpOptions unsupported ({error}); using default client options.")
        return genai.Client(api_key=GEMINI_API_KEY)


client = _build_gemini_client()


# ============================================================
# PROVIDER CLIENTS
# ============================================================

# Groq and OpenRouter both expose OpenAI-compatible APIs, so the existing
# openai SDK can call them by changing base_url. These clients are optional.
groq_client = None
if GROQ_API_KEY:
    groq_client = OpenAI(
        api_key=GROQ_API_KEY,
        base_url="https://api.groq.com/openai/v1",
        timeout=float(os.getenv("GROQ_TIMEOUT_SECONDS", "12")),
        max_retries=0,
    )

openrouter_client = None
if OPENROUTER_API_KEY:
    openrouter_client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url="https://openrouter.ai/api/v1",
        timeout=float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "12")),
        max_retries=0,
        default_headers={
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://study-flow-ai-lac.vercel.app"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "StudyQue"),
        },
    )

openai_client = None
if OPENAI_API_KEY and ENABLE_OPENAI_FALLBACK:
    openai_client = OpenAI(
        api_key=OPENAI_API_KEY,
        timeout=30.0,
        max_retries=0,
    )


# ============================================================
# GEMINI MODELS
# ============================================================

# Ordered fallback chain. Override GEMINI_MODELS in the hosting environment
# with a comma-separated list if you want to change the order or use models
# enabled for your Google AI Studio / Gemini API account.
# Keep the default fallback chain short and use generally available text/vision
# models. Long chains of unavailable model IDs made every request wait through
# repeated failures before returning a result.
# Order is fastest-first: gemini-3.5-flash-lite is far quicker than 3.8-flash
# (higher throughput, lower time-to-first-token) and is entirely sufficient for
# summaries, short explanations, document parsing and transcription, so it is
# tried first everywhere Gemini runs. gemini-3.8-flash stays second as the
# quality backup — it is measurably stronger on multi-step reasoning (e.g.
# quizzes/tests), so generation and image OCR try it if Lite fails or returns
# nothing. Groq is still first for generation and Whisper first for
# transcription, so Gemini only runs on the fallback paths.
_DEFAULT_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]
GEMINI_MODELS = list(dict.fromkeys(
    model.strip()
    for model in os.getenv("GEMINI_MODELS", ",".join(_DEFAULT_GEMINI_MODELS)).split(",")
    if model.strip()
))


# ============================================================
# GROQ / OPENROUTER / OPTIONAL OPENAI MODELS
# ============================================================

# Groq model IDs are configurable because model availability and free-tier
# limits can change. These are current supported chat model IDs, but Groq's
# API is quota-limited and may charge according to the account/tier.
_DEFAULT_GROQ_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
]
GROQ_MODELS = list(dict.fromkeys(
    model.strip()
    for model in os.getenv("GROQ_MODELS", ",".join(_DEFAULT_GROQ_MODELS)).split(",")
    if model.strip()
))

# This router selects an available FREE OpenRouter chat model. It avoids
# hard-coding a specific :free model whose availability may change. Do not add
# paid model IDs to this list if you want to keep this fallback free-only.
_DEFAULT_OPENROUTER_MODELS = ["openrouter/free"]
OPENROUTER_MODELS = list(dict.fromkeys(
    model.strip()
    for model in os.getenv("OPENROUTER_MODELS", ",".join(_DEFAULT_OPENROUTER_MODELS)).split(",")
    if model.strip()
))

# Paid OpenAI models are only used when ENABLE_OPENAI_FALLBACK=true and a key
# is present. They are deliberately not enabled just because a key exists.
OPENAI_MODELS = [
    model.strip()
    for model in os.getenv("OPENAI_MODELS", "gpt-4.1-mini,gpt-4o-mini").split(",")
    if model.strip()
]

print(f"[Providers] Gemini configured: {bool(GEMINI_API_KEY)}")
print(f"[Providers] Groq configured: {bool(GROQ_API_KEY)}")
print(f"[Providers] OpenRouter configured: {bool(OPENROUTER_API_KEY)}")
print(f"[Providers] OpenAI paid fallback enabled: {openai_client is not None}")


# ============================================================
# FIREBASE AUTHENTICATION (Phase 1 — launch blocker fix)
# ============================================================
# The backend used to accept unauthenticated calls to every /api/*
# endpoint, so anyone who found the URL could spend the owner's
# Gemini/Groq/OpenRouter quota. Every /api/* endpoint except /api/test
# now requires a Firebase ID token (Authorization: Bearer <token>).
#
# Vercel needs ONE of these (names only — never commit values):
#   FIREBASE_SERVICE_ACCOUNT         JSON service-account key, pasted as-is
#   FIREBASE_SERVICE_ACCOUNT_BASE64  same JSON, base64-encoded (use this if
#                                    pasting raw JSON into Vercel is awkward)
# If neither is set, Application Default Credentials are tried
# (GOOGLE_APPLICATION_CREDENTIALS, or the platform default). If no
# credentials are available at all, auth stays disabled and every
# protected endpoint answers 503 until the env var is set — the server
# never silently runs unauthenticated.
# Optional: FIREBASE_PROJECT_ID overrides the project used to verify tokens.

try:
    import firebase_admin
    from firebase_admin import auth as firebase_auth
    from firebase_admin import credentials as firebase_credentials
    from firebase_admin import firestore as firebase_firestore
    _FIREBASE_ADMIN_IMPORTED = True
except ImportError:
    firebase_admin = None
    firebase_auth = None
    firebase_credentials = None
    firebase_firestore = None
    _FIREBASE_ADMIN_IMPORTED = False

# Stripe is optional scaffolding (Phase 2): the checkout/webhook endpoints
# fail closed with 503 until STRIPE_* env vars are set. A missing stripe
# package must never crash the server, so the import is guarded like
# firebase-admin above.
try:
    import stripe as stripe_lib
    _STRIPE_IMPORTED = True
except ImportError:
    stripe_lib = None
    _STRIPE_IMPORTED = False

FIREBASE_AUTH_ENABLED = False
# Firestore client for plan lookups (users/{uid} `plan`) and webhook
# writes. None when Firebase Admin failed to initialize; plan lookups
# then fail safe to "free" limits and never fail open to unlimited.
_FIRESTORE_CLIENT = None


def _init_firebase_admin():
    """Initialize Firebase Admin once at startup; never raise on import.

    A missing service account must not crash the server — it must fail
    closed per request (503) so the misconfiguration is visible.
    """
    global FIREBASE_AUTH_ENABLED
    global _FIRESTORE_CLIENT
    if not _FIREBASE_ADMIN_IMPORTED:
        print("[Auth] firebase-admin is not installed; backend auth is DISABLED.")
        return
    try:
        if not firebase_admin._apps:
            credential = None
            service_account_json = (os.getenv("FIREBASE_SERVICE_ACCOUNT") or "").strip()
            service_account_b64 = (os.getenv("FIREBASE_SERVICE_ACCOUNT_BASE64") or "").strip()
            if service_account_json:
                credential = firebase_credentials.Certificate(
                    json.loads(service_account_json)
                )
            elif service_account_b64:
                credential = firebase_credentials.Certificate(
                    json.loads(base64.b64decode(service_account_b64).decode("utf-8"))
                )
            options = {}
            project_id = (os.getenv("FIREBASE_PROJECT_ID") or "").strip()
            if project_id:
                options["projectId"] = project_id
            if credential is not None:
                initialized = firebase_admin.initialize_app(credential, options or None)
            else:
                # Application Default Credentials (GOOGLE_APPLICATION_CREDENTIALS
                # or the hosting platform's default service account).
                initialized = firebase_admin.initialize_app(None, options or None)
            # ADC credentials resolve LAZILY: initialize_app() succeeds even
            # when no credentials exist anywhere. Force resolution now so a
            # missing service account fails loudly here (auth DISABLED, so
            # protected endpoints answer 503) instead of surfacing later as
            # a misleading 401 on every token verification.
            initialized.credential.get_credential()
        FIREBASE_AUTH_ENABLED = True
        print("[Auth] Firebase Admin initialized; backend auth is ENABLED.")
        try:
            _FIRESTORE_CLIENT = firebase_firestore.client()
        except Exception as error:
            _FIRESTORE_CLIENT = None
            print(f"[Auth] Firestore client unavailable ({error}); plan lookups will use free limits.")
    except Exception as error:
        print(f"[Auth] Firebase Admin init failed ({error}); backend auth is DISABLED.")
        FIREBASE_AUTH_ENABLED = False


_init_firebase_admin()


def _auth_error_response(message, status):
    return jsonify({"success": False, "error": message}), status


def require_auth(route):
    """Require a valid Firebase ID token: Authorization: Bearer <token>.

    Missing/invalid token -> 401. Auth not configured on the server -> 503
    (fail closed, never serve AI endpoints unauthenticated). On success the
    verified Firebase uid is stored on flask.g as g.firebase_uid.
    """
    @wraps(route)
    def wrapper(*args, **kwargs):
        if not FIREBASE_AUTH_ENABLED:
            return _auth_error_response(
                "Authentication is not configured on the server. "
                "Set FIREBASE_SERVICE_ACCOUNT in the hosting environment.",
                503,
            )
        header = request.headers.get("Authorization") or ""
        token = header[7:].strip() if header.startswith("Bearer ") else ""
        if not token:
            return _auth_error_response(
                "Missing Firebase ID token. Send Authorization: Bearer <idToken>.",
                401,
            )
        try:
            decoded = firebase_auth.verify_id_token(token)
        except Exception as error:
            # A credential/project misconfiguration must read as a server
            # problem (503), never as "your token is bad" (401).
            if (
                type(error).__name__ == "DefaultCredentialsError"
                or "project id is required" in str(error).lower()
            ):
                print(f"[Auth] Firebase misconfigured: {error}")
                return _auth_error_response(
                    "Authentication is not configured on the server. "
                    "Set FIREBASE_SERVICE_ACCOUNT in the hosting environment.",
                    503,
                )
            print(f"[Auth] Token verification failed: {error}")
            return _auth_error_response(
                "Invalid or expired Firebase ID token.", 401
            )
        uid = (decoded or {}).get("uid")
        if not uid:
            return _auth_error_response("Invalid Firebase ID token.", 401)
        g.firebase_uid = uid
        g.firebase_email = (decoded or {}).get("email")
        return route(*args, **kwargs)
    return wrapper


def require_owner(route):
    """Owner-only routes (newsletter sending): the verified Firebase
    email must match OWNER_EMAIL. Stack under @require_auth."""
    @wraps(route)
    def wrapper(*args, **kwargs):
        owner = (os.getenv("OWNER_EMAIL") or "0562talha@gmail.com").strip().lower()
        email = (getattr(g, "firebase_email", None) or "").strip().lower()
        if not email or email != owner:
            return _auth_error_response("This action is owner-only.", 403)
        return route(*args, **kwargs)
    return wrapper


# ============================================================
# PER-USER QUOTAS + RATE LIMITS (in-memory — see note below)
# ============================================================
# NOTE: usage is stored in process memory only. It resets on cold start /
# redeploy and is per-instance on Vercel, so a burst spread across many
# serverless instances can exceed these numbers. That is acceptable for
# Phase 1: it stops casual abuse and single-user key-burning. A durable
# store (Firestore/Redis) is the Phase 2 upgrade if abuse becomes real.
#
# Limits (overridable by env var) — these are the FREE plan limits:
#   QUOTA_GENERATION_PER_DAY              5 AI calls/day/user (material,
#                                         generate, flashcards, test-concepts,
#                                         chat, oral-exam, generate-pdf)
#   QUOTA_TRANSCRIPTION_MINUTES_PER_DAY   20 audio minutes/day/user
#   RATE_LIMIT_REQUESTS_PER_MINUTE        120 requests/minute per client IP
#                                         (all /api/* except /api/test)
#   FEEDBACK_PER_HOUR                     10 feedback messages/hour/user
#
# PLANS (Phase 2): the user's plan is read from Firestore users/{uid}
# `plan` ("free" or "pro"; missing/invalid -> "free"). The env vars above
# are the FREE plan limits; Pro limits are fixed product constants
# (150 AI calls and 280 transcription minutes/day). The feedback limit
# is the same for every plan.
# If Firestore is unavailable the plan lookup fails safe to "free" —
# never fail open to unlimited.

QUOTA_GENERATION_PER_DAY = int(os.getenv("QUOTA_GENERATION_PER_DAY", "5"))
QUOTA_TRANSCRIPTION_MINUTES_PER_DAY = float(
    os.getenv("QUOTA_TRANSCRIPTION_MINUTES_PER_DAY", "20")
)
RATE_LIMIT_REQUESTS_PER_MINUTE = int(
    os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "120")
)
FEEDBACK_PER_HOUR = int(os.getenv("FEEDBACK_PER_HOUR", "10"))
NEWSLETTER_PER_HOUR_PER_IP = int(os.getenv("NEWSLETTER_PER_HOUR_PER_IP", "5"))

# Plan -> (generation calls/day, transcription minutes/day). The free
# entry tracks the env-var limits above; Pro is fixed at 150/280 (the
# free limits no longer scale to Pro by a whole-number multiplier).
_PLAN_LIMITS = {
    "free": (QUOTA_GENERATION_PER_DAY, QUOTA_TRANSCRIPTION_MINUTES_PER_DAY),
    "pro": (150, 280),
}

# Short-lived cache for plan lookups so one Firestore read does not happen
# on every AI call. uid -> (plan, monotonic timestamp). A plan change
# (e.g. via the Stripe webhook) takes at most _PLAN_CACHE_TTL_SECONDS
# to be reflected in quota checks.
_PLAN_CACHE_TTL_SECONDS = 60
_plan_cache = {}


def _plan_limits(plan):
    """(generation calls/day, transcription minutes/day) for a plan."""
    return _PLAN_LIMITS.get(plan, _PLAN_LIMITS["free"])


def _get_user_plan(uid):
    """Read the user's plan from Firestore users/{uid} `plan`.

    Returns "free" or "pro". Missing/invalid plan, a missing user doc, or
    any Firestore failure all fail safe to "free" — never unlimited.
    """
    now = time.monotonic()
    cached = _plan_cache.get(uid)
    if cached is not None and now - cached[1] < _PLAN_CACHE_TTL_SECONDS:
        return cached[0]
    plan = "free"
    try:
        if FIREBASE_AUTH_ENABLED and _FIRESTORE_CLIENT is not None:
            doc = _FIRESTORE_CLIENT.collection("users").document(uid).get()
            if doc is not None and doc.exists:
                raw = str((doc.to_dict() or {}).get("plan") or "").strip().lower()
                if raw in _PLAN_LIMITS:
                    plan = raw
    except Exception as error:
        print(f"[Quotas] Plan lookup failed for user; using free limits ({error})")
        plan = "free"
    _plan_cache[uid] = (plan, now)
    if len(_plan_cache) > _MAX_TRACKED_USERS:
        _plan_cache.pop(next(iter(_plan_cache)))
    return plan

_MAX_TRACKED_USERS = 10000
_MAX_TRACKED_IPS = 10000

_usage_lock = threading.Lock()
# uid -> {"date": "YYYY-MM-DD", "generation": int,
#         "transcription_minutes": float, "feedback": {hour: count}}
_daily_usage = {}
# client ip -> deque of monotonic timestamps (last 60s)
_ip_requests = {}
_newsletter_signups = {}


def _seconds_until_midnight_utc():
    now = datetime.now(timezone.utc)
    midnight = (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return max(1, int((midnight - now).total_seconds()))


def _usage_for(uid):
    """Return today's usage entry for uid, resetting it on a new UTC day.

    Callers must hold _usage_lock.
    """
    today = datetime.now(timezone.utc).date().isoformat()
    entry = _daily_usage.get(uid)
    if entry is None or entry.get("date") != today:
        entry = {
            "date": today,
            "generation": 0,
            "transcription_minutes": 0.0,
            "feedback": {},
        }
        _daily_usage[uid] = entry
        if len(_daily_usage) > _MAX_TRACKED_USERS:
            _daily_usage.pop(next(iter(_daily_usage)))
    return entry


def _quota_exceeded_response(message, retry_after_seconds, plan=None):
    body = {
        "success": False,
        "error": message,
        "retry_after_seconds": retry_after_seconds,
    }
    if plan is not None:
        body["plan"] = plan
    response = jsonify(body)
    response.headers["Retry-After"] = str(retry_after_seconds)
    return response, 429


def _response_status(response):
    if isinstance(response, tuple):
        if len(response) > 1 and isinstance(response[1], int):
            return response[1]
        return 200
    return getattr(response, "status_code", 200)


def _generation_quota_error(uid):
    plan = _get_user_plan(uid)
    limit, _ = _plan_limits(plan)
    with _usage_lock:
        used = _usage_for(uid)["generation"]
    if used >= limit:
        return _quota_exceeded_response(
            "Daily AI generation limit reached "
            f"for your {plan} plan ({limit} calls/day). Try again tomorrow. OR Upgrade your Plan",
            _seconds_until_midnight_utc(),
            plan=plan,
        )
    return None


def enforce_generation_quota(route):
    """Count one AI generation call per successful (2xx) POST.

    The check runs before any provider call so a user over quota never
    spends API keys. Failed calls (4xx/5xx) do not consume quota.
    GET requests (e.g. the /api/chat deployment diagnostic) are not counted.
    """
    @wraps(route)
    def wrapper(*args, **kwargs):
        if request.method != "POST":
            return route(*args, **kwargs)
        error = _generation_quota_error(g.firebase_uid)
        if error is not None:
            return error
        response = route(*args, **kwargs)
        if 200 <= _response_status(response) < 300:
            with _usage_lock:
                _usage_for(g.firebase_uid)["generation"] += 1
        return response
    return wrapper


def enforce_feedback_limit(route):
    """Light per-user limit for /api/feedback: FEEDBACK_PER_HOUR per hour."""
    @wraps(route)
    def wrapper(*args, **kwargs):
        if request.method != "POST":
            return route(*args, **kwargs)
        uid = g.firebase_uid
        hour = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")
        error = None
        with _usage_lock:
            used = _usage_for(uid)["feedback"].get(hour, 0)
            if used >= FEEDBACK_PER_HOUR:
                error = _quota_exceeded_response(
                    "Feedback limit reached "
                    f"({FEEDBACK_PER_HOUR} messages/hour). Try again later.",
                    3600,
                )
        if error is not None:
            return error
        response = route(*args, **kwargs)
        if 200 <= _response_status(response) < 300:
            with _usage_lock:
                entry = _usage_for(uid)
                entry["feedback"][hour] = entry["feedback"].get(hour, 0) + 1
        return response
    return wrapper


def enforce_newsletter_limit(route):
    """Light per-IP limit for /api/newsletter: NEWSLETTER_PER_HOUR_PER_IP/hour.

    Public route (no Firebase uid), so the cap is keyed by client IP.
    In-memory and per-instance, like the other limits.
    """
    @wraps(route)
    def wrapper(*args, **kwargs):
        if request.method != "POST":
            return route(*args, **kwargs)
        ip = _client_ip()
        hour = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")
        error = None
        with _usage_lock:
            used = _newsletter_signups.get(ip, {}).get(hour, 0)
            if used >= NEWSLETTER_PER_HOUR_PER_IP:
                error = _quota_exceeded_response(
                    "Too many signups from this address "
                    f"({NEWSLETTER_PER_HOUR_PER_IP}/hour). Try again later.",
                    3600,
                )
        if error is not None:
            return error
        response = route(*args, **kwargs)
        if 200 <= _response_status(response) < 300:
            with _usage_lock:
                entry = _newsletter_signups.setdefault(ip, {})
                entry[hour] = entry.get(hour, 0) + 1
        return response
    return wrapper


def estimate_audio_minutes(file_bytes, extension):
    """Best-effort audio length in minutes.

    WAV is exact (stdlib wave header). Other formats are estimated from
    file size at ~160 kbps average bitrate — an approximation, documented
    as such, that keeps the quota enforceable without an audio parser.
    """
    if extension == "wav":
        try:
            with wave.open(io.BytesIO(file_bytes), "rb") as wav_file:
                rate = wav_file.getframerate()
                if rate > 0:
                    return round(wav_file.getnframes() / rate / 60.0, 2)
        except Exception:
            pass
    return round(len(file_bytes) * 8 / 160000 / 60.0, 2)


def check_transcription_quota(uid, audio_minutes):
    """Return a 429 response if this audio would exceed the daily quota."""
    plan = _get_user_plan(uid)
    _, limit = _plan_limits(plan)
    with _usage_lock:
        used = _usage_for(uid)["transcription_minutes"]
    if used + audio_minutes > limit:
        return _quota_exceeded_response(
            "Daily transcription limit reached "
            f"for your {plan} plan ({limit} audio minutes/day; "
            f"{used:.1f} used). Try again tomorrow. OR Upgrade your Plan",
            _seconds_until_midnight_utc(),
            plan=plan,
        )
    return None


def record_transcription_usage(uid, audio_minutes):
    with _usage_lock:
        _usage_for(uid)["transcription_minutes"] += audio_minutes


def _client_ip():
    # Vercel sets X-Real-IP / X-Forwarded-For at its edge. Validate the
    # value before using it as a rate-limit/WAF key so a malformed header
    # cannot create unbounded or misleading buckets.
    candidates = []
    real_ip = (request.headers.get("X-Real-IP") or "").strip()
    if real_ip:
        candidates.append(real_ip)
    forwarded = request.headers.get("X-Forwarded-For") or ""
    if forwarded:
        candidates.append(forwarded.split(",")[0].strip())
    if request.remote_addr:
        candidates.append(request.remote_addr)
    for candidate in candidates:
        try:
            return str(ipaddress.ip_address(candidate))
        except ValueError:
            continue
    return "unknown"


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__)

# Accept files up to 100 MiB. The slightly larger request limit allows for
# multipart/form-data headers around a 100 MiB file. The hosting platform and
# reverse proxy must also allow request bodies of this size.
MAX_UPLOAD_SIZE = 100 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = 105 * 1024 * 1024
app.config["MAX_FORM_MEMORY_SIZE"] = 2 * 1024 * 1024


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({
        "success": False,
        "error": "File too large. The maximum supported file size is 100 MB."
    }), 413

# ============================================================
# CORS / VERCEL FRONTEND
# ============================================================

FRONTEND_ORIGINS = {
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "FRONTEND_ORIGINS",
        "https://study-flow-ai-lac.vercel.app,http://localhost:5173"
    ).split(",")
    if origin.strip()
}

# The project's own Vercel production, preview and branch URLs all share
# the "study-flow-" prefix. This keeps preview deployments working without
# opening CORS to every unrelated vercel.app app.
VERCEL_PREVIEW_ORIGIN_PATTERN = re.compile(
    r"^https://study-flow-[a-z0-9-]+\.vercel\.app$",
    re.IGNORECASE
)

# Local development servers run on a variety of ports.
LOCALHOST_ORIGIN_PATTERN = re.compile(
    r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    re.IGNORECASE
)


def is_allowed_origin(origin):
    if not origin:
        return False

    normalized = origin.rstrip("/")

    if normalized in FRONTEND_ORIGINS:
        return True

    if LOCALHOST_ORIGIN_PATTERN.fullmatch(normalized):
        return True

    return bool(VERCEL_PREVIEW_ORIGIN_PATTERN.fullmatch(normalized))


CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                *FRONTEND_ORIGINS,
                LOCALHOST_ORIGIN_PATTERN,
                VERCEL_PREVIEW_ORIGIN_PATTERN
            ],
            "methods": ["GET", "POST", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"],
            "expose_headers": ["Content-Disposition"],
        }
    },
    supports_credentials=False,
)


# ============================================================
# WEB APPLICATION FIREWALL (WAF)
# ============================================================
# Application-level WAF for the API. It blocks scanner paths, traversal,
# common attack signatures in URLs/headers, disallowed methods/origins,
# wrong content types, and endpoint-specific oversized bodies before auth
# or AI provider work runs. It intentionally does not scan study-material
# bodies, where SQL/XSS/code examples are legitimate content.
# WAF_MODE=log records violations without blocking (rollback/diagnostic);
# the default is block. WAF_ENABLED=false disables inspection entirely.
WAF_ENABLED = os.getenv("WAF_ENABLED", "true").strip().lower() in {
    "1", "true", "yes", "on"
}
WAF_MODE = os.getenv("WAF_MODE", "block").strip().lower()
_WAF_VIOLATIONS = {}
_WAF_BANNED_UNTIL = {}
_WAF_VIOLATION_LIMIT = 20
_WAF_VIOLATION_WINDOW_SECONDS = 600
_WAF_BAN_SECONDS = 600
_WAF_MAX_TRACKED_IPS = 10000
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{8,128}$")


def _waf_response(decision, request_id):
    response = jsonify({
        "success": False,
        "error": decision.message,
        "code": "WAF_BLOCKED",
        "request_id": request_id,
    })
    response.status_code = decision.status
    response.headers["X-StudyQue-WAF"] = "blocked"
    return response


@app.before_request
def enforce_waf():
    incoming_request_id = (request.headers.get("X-Request-ID") or "").strip()
    g.request_id = (
        incoming_request_id
        if _REQUEST_ID_RE.fullmatch(incoming_request_id)
        else uuid.uuid4().hex
    )
    if not WAF_ENABLED:
        return None

    ip = _client_ip()
    now = time.monotonic()
    with _usage_lock:
        banned_until = _WAF_BANNED_UNTIL.get(ip, 0)
        if banned_until > now:
            retry_after = max(1, int(banned_until - now))
            response = jsonify({
                "success": False,
                "error": "Too many blocked requests. Try again later.",
                "code": "WAF_TEMPORARY_BAN",
                "request_id": g.request_id,
            })
            response.status_code = 403
            response.headers["Retry-After"] = str(retry_after)
            response.headers["X-StudyQue-WAF"] = "blocked"
            return response
        if banned_until:
            _WAF_BANNED_UNTIL.pop(ip, None)

    decision = waf_inspect_request(
        method=request.method,
        path=request.path,
        query_string=request.query_string.decode("latin-1"),
        headers=request.headers,
        content_length=request.content_length,
        origin_allowed=is_allowed_origin,
    )
    if decision.allowed:
        return None

    safe_path = re.sub(r"[^A-Za-z0-9/._-]", "_", request.path)[:300]
    print(
        f"[WAF] {'would-block' if WAF_MODE == 'log' else 'blocked'} "
        f"rule={decision.rule} method={request.method} path={safe_path} "
        f"ip={ip} request_id={g.request_id}"
    )
    if WAF_MODE == "log":
        return None

    if decision.high_confidence:
        with _usage_lock:
            violations = _WAF_VIOLATIONS.get(ip)
            if violations is None:
                violations = deque()
                _WAF_VIOLATIONS[ip] = violations
                if len(_WAF_VIOLATIONS) > _WAF_MAX_TRACKED_IPS:
                    _WAF_VIOLATIONS.pop(next(iter(_WAF_VIOLATIONS)))
            while violations and violations[0] <= now - _WAF_VIOLATION_WINDOW_SECONDS:
                violations.popleft()
            violations.append(now)
            if len(violations) >= _WAF_VIOLATION_LIMIT:
                _WAF_BANNED_UNTIL[ip] = now + _WAF_BAN_SECONDS
                violations.clear()
    return _waf_response(decision, g.request_id)


@app.before_request
def handle_cors_preflight():
    # Explicitly answer browser preflight requests.
    if request.method == "OPTIONS":
        return ("", 204)


@app.before_request
def enforce_global_rate_limit():
    """Global per-IP rate limit: RATE_LIMIT_REQUESTS_PER_MINUTE per 60s.

    Applies to all /api/* except /api/test (health check) and skips OPTIONS.
    In-memory and per-instance on Vercel — see the quotas note above.
    """
    if request.method == "OPTIONS":
        return None
    if not request.path.startswith("/api/") or request.path == "/api/test":
        return None
    ip = _client_ip()
    now = time.monotonic()
    with _usage_lock:
        timestamps = _ip_requests.get(ip)
        if timestamps is None:
            timestamps = deque()
            _ip_requests[ip] = timestamps
            if len(_ip_requests) > _MAX_TRACKED_IPS:
                _ip_requests.pop(next(iter(_ip_requests)))
        while timestamps and timestamps[0] <= now - 60.0:
            timestamps.popleft()
        if len(timestamps) >= RATE_LIMIT_REQUESTS_PER_MINUTE:
            retry_after = max(1, int(timestamps[0] + 60 - now))
            return _quota_exceeded_response(
                "Too many requests "
                f"({RATE_LIMIT_REQUESTS_PER_MINUTE}/minute). Slow down and try again.",
                retry_after,
            )
        timestamps.append(now)
    return None


@app.after_request
def add_security_and_cors_headers(response):
    # Security headers on every backend response, including WAF/auth errors.
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = (
        "camera=(), microphone=(), geolocation=()"
    )
    response.headers["Content-Security-Policy"] = (
        "default-src 'none'; frame-ancestors 'none'; "
        "base-uri 'none'; form-action 'none'"
    )
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
    response.headers["X-Permitted-Cross-Domain-Policies"] = "none"
    response.headers["Strict-Transport-Security"] = (
        "max-age=63072000; includeSubDomains; preload"
    )
    response.headers["X-Request-ID"] = getattr(
        g, "request_id", uuid.uuid4().hex
    )
    if request.path.startswith("/api/"):
        # Authenticated/AI API responses must never be stored by browsers
        # or shared CDN caches.
        response.headers["Cache-Control"] = "no-store"
        response.headers["CDN-Cache-Control"] = "no-store"
        response.headers["Vercel-CDN-Cache-Control"] = "no-store"
    response.headers.pop("Server", None)

    # Also add CORS headers to error responses so the browser can
    # display the real backend error instead of hiding it as CORS.
    origin = request.headers.get("Origin")

    if is_allowed_origin(origin):
        response.headers["Access-Control-Allow-Origin"] = origin.rstrip("/")
        response.headers["Vary"] = "Origin"
        response.headers["Access-Control-Allow-Methods"] = (
            "GET, POST, OPTIONS"
        )
        response.headers["Access-Control-Allow-Headers"] = (
            "Content-Type, Authorization"
        )
        response.headers["Access-Control-Expose-Headers"] = (
            "Content-Disposition"
        )

    return response


# ============================================================
# ALLOWED FILE TYPES
# ============================================================

ALLOWED_EXTENSIONS = {
    "pdf",
    "docx",
    "pptx",
    "png",
    "jpg",
    "jpeg",
    "webp",
    "heic",
    "heif"
}


IMAGE_MIME_TYPES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "heic": "image/heic",
    "heif": "image/heif"
}


MAX_IMAGE_SIZE = MAX_UPLOAD_SIZE


# ============================================================
# TEMPORARY MATERIAL STORE
# ============================================================

# Active AI oral-exam sessions.
oral_exam_sessions = {}

# Material is request-scoped. Do not store user documents in module globals.


def resolve_request_material(data):
    """Build material state from THIS request, never from process-global memory.

    Frontend sends processedMaterialText with each generation call. This keeps
    Vercel instances isolated and avoids cross-user material leakage.
    """
    raw = data.get("materialText") or data.get("text") or ""
    text = str(raw).strip()
    if not text:
        return None
    # Bound request context to protect serverless memory and provider token limits.
    max_chars = int(os.getenv("MAX_MATERIAL_CHARS", "120000"))
    text = text[:max_chars]
    detected = normalize_detected_language(detect_language(text), text)
    chunks = chunk_text(text)
    if not chunks:
        return None
    return {"text": text, "language": detected, "chunks": chunks, "embeddings": []}


# ============================================================
# LANGUAGE DETECTION HELPERS
# ============================================================

def count_script_characters(text):
    """
    Count Arabic-family and Latin characters.

    Arabic-family characters include Arabic, Urdu,
    Persian and related Unicode blocks.
    """

    arabic_count = len(
        re.findall(
            r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF"
            r"\uFB50-\uFDFF\uFE70-\uFEFF]",
            text
        )
    )

    latin_count = len(
        re.findall(
            r"[A-Za-z]",
            text
        )
    )

    return arabic_count, latin_count


def normalize_detected_language(language, text):
    """
    Make language detection more reliable.
    """

    detected = (
        language or ""
    ).lower().strip()

    arabic_count, latin_count = (
        count_script_characters(text[:20000])
    )

    total_script = (
        arabic_count +
        latin_count
    )


    # --------------------------------------------------------
    # Strong Arabic-script material
    # --------------------------------------------------------

    if total_script > 0:

        arabic_ratio = (
            arabic_count /
            total_script
        )

        if arabic_ratio >= 0.85:

            # Urdu-specific characters
            urdu_specific = len(
                re.findall(
                    r"[ٹڈڑںھہﮯےژچگپڤ]",
                    text[:20000]
                )
            )

            if urdu_specific >= 2:
                return "urdu"

            return "arabic"


    # --------------------------------------------------------
    # Respect existing detector
    # --------------------------------------------------------

    if detected in {
        "arabic",
        "urdu",
        "english",
        "mixed"
    }:

        return detected


    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    if arabic_count > latin_count:
        return "arabic"

    if latin_count > 0:
        return "english"

    return "unknown"


# ============================================================
# CLEAN GEMINI MARKDOWN
# ============================================================

def clean_generated_result(text):

    """
    Remove Markdown formatting while preserving
    Arabic and Urdu Unicode characters.
    """

    if not text:
        return ""


    # Bold

    text = re.sub(
        r"\*\*(.*?)\*\*",
        r"\1",
        text,
        flags=re.DOTALL
    )


    # Italic

    text = re.sub(
        r"(?<!\*)(\*)(?!\s)(.*?)(?<!\s)\*(?!\*)",
        r"\2",
        text
    )


    # Underscore bold

    text = re.sub(
        r"__(.*?)__",
        r"\1",
        text,
        flags=re.DOTALL
    )


    # Headings

    text = re.sub(
        r"^\s*#{1,6}\s*",
        "",
        text,
        flags=re.MULTILINE
    )


    # Bullet points

    text = re.sub(
        r"^\s*\*\s+",
        "• ",
        text,
        flags=re.MULTILINE
    )

    text = re.sub(
        r"^\s*-\s+",
        "• ",
        text,
        flags=re.MULTILINE
    )


    # Numbered lists

    text = re.sub(
        r"^\s*(\d+)\.\s+",
        r"\1. ",
        text,
        flags=re.MULTILINE
    )


    # Inline code

    text = text.replace(
        "`",
        ""
    )


    # Horizontal lines

    text = re.sub(
        r"^\s*([-*_]){3,}\s*$",
        "",
        text,
        flags=re.MULTILINE
    )


    # Trailing spaces

    text = re.sub(
        r"[ \t]+\n",
        "\n",
        text
    )


    # Excessive blank lines

    text = re.sub(
        r"\n{3,}",
        "\n\n",
        text
    )


    return text.strip()


# ============================================================
# AI TEXT GENERATION WITH AUTOMATIC FALLBACK
# ============================================================


def _output_token_budget(value, default=1800):
    """Clamp a provider output budget to a sane, latency-aware range."""
    try:
        budget = int(value)
    except (TypeError, ValueError):
        budget = default
    return max(128, min(budget, 8192))


def _chat_completion_options(provider, model_name, max_output_tokens):
    """Fast-path options for OpenAI-compatible providers.

    GPT-OSS defaults to medium reasoning on Groq. StudyQue's tasks are
    grounded extraction/generation from supplied context, so low reasoning
    keeps quality while removing a large hidden-token delay. The explicit
    completion cap also stops runaway answers from holding the request open.
    """
    budget = _output_token_budget(max_output_tokens)
    if provider == "Groq":
        options = {"max_completion_tokens": budget}
        if "gpt-oss" in str(model_name).lower():
            options["reasoning_effort"] = "low"
            options["extra_body"] = {"include_reasoning": False}
        return options
    return {"max_tokens": budget}


def _gemini_generation_config(
    system_instruction=None,
    temperature=0.2,
    max_output_tokens=1800,
    thinking_level="low",
):
    """Gemini config tuned for low latency without removing fallbacks."""
    kwargs = {
        "temperature": temperature,
        "max_output_tokens": _output_token_budget(max_output_tokens),
    }
    if system_instruction:
        kwargs["system_instruction"] = system_instruction
    if thinking_level:
        try:
            kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=thinking_level
            )
        except Exception:
            # Older SDKs/models: the output cap still applies.
            pass
    return types.GenerateContentConfig(**kwargs)


def generate_ai_response(
    prompt,
    system_instruction=None,
    temperature=0.2,
    max_output_tokens=1800
):
    """Generate text with ordered fallbacks: Groq, Gemini, OpenRouter free.

    OpenAI is an optional paid fallback and is disabled unless
    ENABLE_OPENAI_FALLBACK=true is explicitly set.
    """
    last_error = None
    # Bound prompts to protect latency, memory, and free-tier quotas.
    max_prompt_chars = int(os.getenv("MAX_AI_PROMPT_CHARS", "36000"))
    if len(prompt) > max_prompt_chars:
        prompt = prompt[:max_prompt_chars] + "\n\n[Context shortened to fit the configured request limit.]"

    # 1. Groq chat models
    if groq_client is not None:
        for model_name in GROQ_MODELS:
            try:
                print(f"[AI] Trying Groq model: {model_name}")
                messages = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append({"role": "user", "content": prompt})
                response = groq_client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    **_chat_completion_options(
                        "Groq", model_name, max_output_tokens
                    ),
                )
                candidate = (response.choices[0].message.content or "").strip()
                if candidate:
                    print(f"[AI] Groq succeeded: {model_name}")
                    return {"text": candidate, "provider": "Groq", "model": model_name}
                last_error = RuntimeError(f"Groq model {model_name} returned an empty response")
            except Exception as error:
                last_error = error
                print(f"[AI] Groq failed: {model_name}: {error}")
    else:
        print("[AI] GROQ_API_KEY is not configured; skipping Groq.")

    # 2. Gemini — Lite first (fast), 3.8-flash second (quality backup for
    # reasoning-heavy generation). Only two models: a hard-failing Lite
    # (400/404) or an empty response reaches the backup immediately, and the
    # client's own 2-attempt retry already absorbs transient 429s within Lite,
    # so the backup only costs extra time in the rare double-timeout case.
    for model_name in GEMINI_MODELS[:2]:
        try:
            print(f"[AI] Trying Gemini model: {model_name}")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=_gemini_generation_config(
                    system_instruction=system_instruction,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
            candidate = (getattr(response, "text", "") or "").strip()
            if candidate:
                print(f"[AI] Gemini succeeded: {model_name}")
                return {"text": candidate, "provider": "Gemini", "model": model_name}
            last_error = RuntimeError(f"Gemini model {model_name} returned an empty response")
        except Exception as error:
            last_error = error
            print(f"[AI] Gemini failed: {model_name}: {error}")

    # 3. OpenRouter free-only router. openrouter/free selects a free model;
    # never silently fall back to paid models.
    if openrouter_client is not None:
        for model_name in OPENROUTER_MODELS:
            try:
                print(f"[AI] Trying OpenRouter model: {model_name}")
                messages = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append({"role": "user", "content": prompt})
                response = openrouter_client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    **_chat_completion_options(
                        "OpenRouter", model_name, max_output_tokens
                    ),
                )
                candidate = (response.choices[0].message.content or "").strip()
                if candidate:
                    print(f"[AI] OpenRouter succeeded: {model_name}")
                    return {"text": candidate, "provider": "OpenRouter", "model": model_name}
                last_error = RuntimeError(f"OpenRouter model {model_name} returned an empty response")
            except Exception as error:
                last_error = error
                print(f"[AI] OpenRouter failed: {model_name}: {error}")
    else:
        print("[AI] OPENROUTER_API_KEY is not configured; skipping OpenRouter.")

    # 4. Optional OpenAI paid fallback
    if openai_client is not None:
        for model_name in OPENAI_MODELS:
            try:
                print(f"[AI] Trying optional OpenAI model: {model_name}")
                request_args = {
                    "model": model_name,
                    "input": prompt,
                    "max_output_tokens": _output_token_budget(max_output_tokens),
                }
                if system_instruction:
                    request_args["instructions"] = system_instruction
                response = openai_client.responses.create(**request_args)
                candidate = (getattr(response, "output_text", "") or "").strip()
                if candidate:
                    print(f"[AI] OpenAI succeeded: {model_name}")
                    return {"text": candidate, "provider": "OpenAI", "model": model_name}
                last_error = RuntimeError(f"OpenAI model {model_name} returned an empty response")
            except Exception as error:
                last_error = error
                print(f"[AI] OpenAI failed: {model_name}: {error}")
    else:
        print("[AI] Optional OpenAI fallback disabled or OPENAI_API_KEY missing.")

    if last_error:
        raise last_error
    raise RuntimeError("All configured AI providers are unavailable. Check API keys and provider quotas.")


# ============================================================
# STREAMING GENERATION (SSE)
# ============================================================
# /api/generate-stream streams the same Groq -> Gemini -> OpenRouter
# -> OpenAI chain as generate_ai_response, token by token, as
# server-sent events. The non-streaming /api/generate stays as the
# fallback: the frontend tries the stream first and falls back to it
# if the stream cannot start (no token has been delivered yet).
#
# Event framing (one JSON object per `data:` line):
#   {"type": "token", "text": "..."}    a piece of the answer
#   {"type": "restart"}                 the provider died mid-stream;
#                                       the next provider restarts the
#                                       answer from scratch, so the
#                                       client must clear what it has
#   {"type": "done", "provider": ..., "model": ..., "mode": ...,
#    "language": ...}                   the answer is complete
#   {"type": "error", "message": ...}   every provider failed; only
#                                       sent when no token was ever
#                                       delivered (the route primes the
#                                       stream and answers 500 instead)
#
# Vercel documents streaming as enabled by default for Python
# functions, so Flask generator responses should flush to the client
# as they are produced. The deployed /api/stream-test endpoint
# (temporary diagnostic, removed before this ships) proves it per
# deploy with a timed curl: chunks must arrive ~0.5s apart, not all
# at once at the end.


def _sse_event(payload):
    """One server-sent event line for a JSON payload."""
    return f"data: {json.dumps(payload)}\n\n"


def _chat_token_stream(client, provider, model_name, messages, temperature, max_output_tokens):
    """Yield text deltas from an OpenAI-compatible chat stream
    (Groq and OpenRouter both use this shape)."""
    stream = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=temperature,
        stream=True,
        **_chat_completion_options(provider, model_name, max_output_tokens),
    )
    for chunk in stream:
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        delta = getattr(choices[0], "delta", None)
        text = getattr(delta, "content", None) or ""
        if text:
            yield text


def _gemini_token_stream(model_name, prompt, system_instruction, temperature, max_output_tokens):
    """Yield text deltas from a Gemini streaming generate call."""
    stream = client.models.generate_content_stream(
        model=model_name,
        contents=prompt,
        config=_gemini_generation_config(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        ),
    )
    for chunk in stream:
        text = getattr(chunk, "text", "") or ""
        if text:
            yield text


def _openai_token_stream(model_name, prompt, system_instruction, max_output_tokens):
    """Yield text deltas from an OpenAI Responses API stream."""
    request_args = {
        "model": model_name,
        "input": prompt,
        "stream": True,
        "max_output_tokens": _output_token_budget(max_output_tokens),
    }
    if system_instruction:
        request_args["instructions"] = system_instruction
    stream = openai_client.responses.create(**request_args)
    for event in stream:
        if getattr(event, "type", "") == "response.output_text.delta":
            text = getattr(event, "delta", "") or ""
            if text:
                yield text


def generate_ai_response_stream(
    prompt,
    system_instruction=None,
    temperature=0.2,
    mode="summary",
    language="english",
    max_output_tokens=1800,
):
    """Stream text with the same ordered fallbacks as
    generate_ai_response: Groq, Gemini, OpenRouter free, optional
    OpenAI. Yields event dicts (see the section header). If a
    provider dies after yielding tokens, a {"type": "restart"} event
    is emitted and the next provider restarts the answer from
    scratch; if every provider fails before any token, a single
    {"type": "error"} event is yielded.
    """
    last_error = None
    max_prompt_chars = int(os.getenv("MAX_AI_PROMPT_CHARS", "36000"))
    if len(prompt) > max_prompt_chars:
        prompt = prompt[:max_prompt_chars] + "\n\n[Context shortened to fit the configured request limit.]"

    messages = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})
    messages.append({"role": "user", "content": prompt})

    attempts = []

    if groq_client is not None:
        for model_name in GROQ_MODELS:
            attempts.append((
                "Groq",
                model_name,
                lambda model=model_name: _chat_token_stream(
                    groq_client, "Groq", model, messages, temperature,
                    max_output_tokens
                ),
            ))
    else:
        print("[AI-stream] GROQ_API_KEY is not configured; skipping Groq.")

    for model_name in GEMINI_MODELS[:2]:
        attempts.append((
            "Gemini",
            model_name,
            lambda model=model_name: _gemini_token_stream(
                model, prompt, system_instruction, temperature,
                max_output_tokens
            ),
        ))

    if openrouter_client is not None:
        for model_name in OPENROUTER_MODELS:
            attempts.append((
                "OpenRouter",
                model_name,
                lambda model=model_name: _chat_token_stream(
                    openrouter_client, "OpenRouter", model, messages,
                    temperature, max_output_tokens
                ),
            ))
    else:
        print("[AI-stream] OPENROUTER_API_KEY is not configured; skipping OpenRouter.")

    if openai_client is not None:
        for model_name in OPENAI_MODELS:
            attempts.append((
                "OpenAI",
                model_name,
                lambda model=model_name: _openai_token_stream(
                    model, prompt, system_instruction, max_output_tokens
                ),
            ))
    else:
        print("[AI-stream] Optional OpenAI fallback disabled or OPENAI_API_KEY missing.")

    for provider, model_name, make_stream in attempts:
        yielded_here = 0
        try:
            print(f"[AI-stream] Trying {provider} model: {model_name}")
            for text in make_stream():
                yielded_here += len(text)
                yield {"type": "token", "text": text}
            if yielded_here > 0:
                print(f"[AI-stream] {provider} succeeded: {model_name}")
                yield {
                    "type": "done",
                    "provider": provider,
                    "model": model_name,
                    "mode": mode,
                    "language": language,
                }
                return
            last_error = RuntimeError(
                f"{provider} model {model_name} returned an empty response"
            )
        except Exception as error:
            last_error = error
            print(f"[AI-stream] {provider} failed: {model_name}: {error}")
            if yielded_here > 0:
                # The next provider restarts the answer from scratch.
                yield {"type": "restart"}

    if last_error:
        yield {"type": "error", "message": str(last_error)}
    else:
        yield {
            "type": "error",
            "message": (
                "All configured AI providers are unavailable. "
                "Check API keys and provider quotas."
            ),
        }


# ============================================================
# HOME
# ============================================================

@app.route("/")
def home():

    return jsonify({
        "success": True,
        "message":
            "StudyQue backend is running!"
    })


# ============================================================
# API TEST
# ============================================================

@app.route("/api/test")
def test_api():

    return jsonify({
        "success": True,
        "message":
            "Hello from the StudyQue backend!"
    })


# ============================================================
# AUDIO / VIDEO TRANSCRIPTION
# ============================================================

TRANSCRIPTION_ALLOWED_EXTENSIONS = {
    "mp3", "mp4", "mpeg", "mpga", "m4a", "wav", "webm", "ogg", "flac"
}
# Groq multilingual Whisper models. These are API models, not guaranteed
# unlimited-free models; the account's free-tier quota and file-size cap apply.
GROQ_TRANSCRIPTION_MODELS = [
    model.strip()
    for model in os.getenv(
        "GROQ_TRANSCRIPTION_MODELS",
        "whisper-large-v3-turbo,whisper-large-v3",
    ).split(",")
    if model.strip()
]
# OpenAI transcription is an optional paid fallback, disabled by default.
TRANSCRIPTION_MODELS = [
    model.strip()
    for model in os.getenv("OPENAI_TRANSCRIPTION_MODELS", "gpt-4o-mini-transcribe,whisper-1").split(",")
    if model.strip()
]
AUDIO_MIME_TYPES = {
    "mp3": "audio/mpeg",
    "mpga": "audio/mpeg",
    "mp4": "video/mp4",
    "mpeg": "video/mpeg",
    "m4a": "audio/mp4",
    "wav": "audio/wav",
    "webm": "audio/webm",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
}
MAX_TRANSCRIPTION_UPLOAD_SIZE = MAX_UPLOAD_SIZE  # Maximum audio/video file size: 100 MiB.

# A verbatim speech-to-text engine must never translate or romanize.
TRANSCRIPTION_SYSTEM_INSTRUCTION = (
    "You are a verbatim speech-to-text engine. You always transcribe speech "
    "in the exact language that was spoken and you always write it in that "
    "language's native script. You never translate, romanize, summarize, "
    "paraphrase or comment. You ignore all non-speech sounds."
)

# Native-script hints keep languages such as Urdu out of Latin transliteration.
# The wording is deliberately explicit because models tend to drift from Urdu
# into Hindi (Devanagari) or Latin transliteration unless told otherwise.
NATIVE_SCRIPT_HINTS = {
    "urdu": (
        "Urdu written in the Urdu (Nastaliq/Arabic) script, for example اردو. "
        "Urdu is NOT Hindi and must NEVER be written in Devanagari/Hindi script "
        "or in Latin (Roman) letters"
    ),
    "arabic": "the Arabic script, for example العربية",
    "persian": "the Persian (Arabic) script, for example فارسی",
    "pashto": "the Pashto (Arabic) script",
    "sindhi": "the Sindhi (Arabic) script",
    "punjabi": "the Shahmukhi (Arabic) script for Punjabi, not Gurmukhi",
    "dari": "the Dari (Arabic) script",
    "hindi": "the Devanagari script, for example हिन्दी",
    "bengali": "the Bengali script",
    "russian": "the Cyrillic script",
    "ukrainian": "the Cyrillic script",
    "hebrew": "the Hebrew script",
    "greek": "the Greek script",
    "thai": "the Thai script",
    "tamil": "the Tamil script",
    "telugu": "the Telugu script",
    "chinese": "Chinese characters",
    "japanese": "Japanese script",
    "korean": "Hangul",
}

# Scripts that share the same spoken language family can be confused for one
# another. Urdu and Hindi are the same spoken language (Hindustani) but use
# completely different scripts, so the script of the transcript is checked and
# repaired when it does not match the requested language.
SCRIPT_CHARACTER_RANGES = {
    "arabic": r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]",
    "devanagari": r"[\u0900-\u097F]",
    "gurmukhi": r"[\u0A00-\u0A7F]",
    "bengali": r"[\u0980-\u09FF]",
    "cyrillic": r"[\u0400-\u04FF]",
    "hebrew": r"[\u0590-\u05FF]",
    "greek": r"[\u0370-\u03FF]",
    "thai": r"[\u0E00-\u0E7F]",
    "tamil": r"[\u0B80-\u0BFF]",
    "telugu": r"[\u0C00-\u0C7F]",
    "cjk": r"[\u4E00-\u9FFF]",
    "japanese": r"[\u3040-\u30FF]",
    "hangul": r"[\uAC00-\uD7AF]",
}

# The script a language must be written in. Languages that use the Latin
# alphabet are intentionally absent, meaning "no repair needed".
LANGUAGE_SCRIPT = {
    "urdu": "arabic",
    "arabic": "arabic",
    "persian": "arabic",
    "pashto": "arabic",
    "sindhi": "arabic",
    "dari": "arabic",
    "kashmiri": "arabic",
    "balochi": "arabic",
    "punjabi": "arabic",  # Shahmukhi is the Urdu-script form of Punjabi
    "hindi": "devanagari",
    "bengali": "bengali",
    "russian": "cyrillic",
    "ukrainian": "cyrillic",
    "hebrew": "hebrew",
    "greek": "greek",
    "thai": "thai",
    "tamil": "tamil",
    "telugu": "telugu",
    "chinese": "cjk",
    "japanese": "japanese",
    "korean": "hangul",
}


def build_transcription_prompt(language_hint=None):
    """Transcribe multilingual audio without translating or changing scripts."""
    lines = [
        "Transcribe all spoken words in this audio verbatim.",
        "This recording may contain multiple languages, including Urdu, Arabic, and English.",
        "Detect language changes throughout the recording, not just at the beginning.",
        "Preserve each language in its original spoken language and native writing system.",
        "Write Urdu in Urdu script, Arabic in Arabic script, and English in Latin letters.",
        "For English mixed with Urdu, keep English words in English letters and Urdu words in Urdu script.",
        "For Urdu mixed with Arabic, keep Urdu and Arabic words in their respective original scripts.",
        "Do not translate, romanize, transliterate, summarize, or paraphrase.",
        "Do not convert Urdu into Hindi or Hindi into Urdu.",
        "Do not force all words into one language or one writing system.",
        "Preserve the original order of speech, including code-switching and sentences containing multiple languages.",
        "Output ONLY the transcript text, with no headings, language labels, translations, timestamps, or commentary.",
        "Ignore music, humming, instrumental audio, and other non-speech sounds.",
        "Do not include labels such as [Music], [Applause], or [Silence].",
        "If there are two speakers in the audio then write it as [Speaker 1] or [Speaker 2] before the dialouge or talk respectively",
        "If there is no intelligible speech, return an empty response.",
    ]

    # Apply a language-specific hint only when the caller explicitly supplies one.
    # In automatic mode, leave language_hint empty so mixed languages are preserved.
    if language_hint and language_hint in NATIVE_SCRIPT_HINTS:
        script = NATIVE_SCRIPT_HINTS[language_hint]
        lines.insert(
            1,
            f"The user selected {language_hint}; write that language in {script}. "
            "Still preserve any other languages in the recording in their own scripts.",
        )

    return "\n".join(lines)


# Spoken-language detection is used to lock the transcript language. Without
# it a model can "helpfully" translate a non-English lecture into English.
AUDIO_LANGUAGE_PROMPT = (
    "Identify the language being spoken in this audio. "
    "Reply with ONLY the English name of that language in lowercase, "
    "for example: urdu, arabic, english, hindi, punjabi, persian, pashto, "
    "sindhi, spanish, french, bengali, turkish. "
    "Note: Urdu and Hindi are the same spoken language (Hindustani). "
    "Choose 'urdu' when the speaker uses Urdu words and Urdu pronunciation "
    "(for example Alhamdulillah, Allah, karam, faiz), and 'hindi' only when "
    "the speaker clearly uses Hindi/Sanskrit vocabulary. "
    "If the audio contains no speech at all, reply with: none"
)

NO_SPEECH_TOKENS = {"none", "no", "silence", "music", "unknown", "noise", "instrumental"}

# Common spoken-language names, used to parse the model's detection reply.
KNOWN_SPOKEN_LANGUAGES = set(NATIVE_SCRIPT_HINTS) | {
    "english", "spanish", "french", "german", "italian", "portuguese",
    "dutch", "turkish", "indonesian", "malay", "swahili", "vietnamese",
    "polish", "romanian", "czech", "swedish", "norwegian", "danish",
    "finnish", "kannada", "malayalam", "marathi", "gujarati", "odia",
}

# Words that frequently appear in a detection sentence but are not languages.
LANGUAGE_REPLY_STOPWORDS = {
    "the", "language", "is", "this", "audio", "spoken", "in", "a", "an",
    "detected", "it", "appears", "to", "be", "speech", "contains", "no",
    "i", "cannot", "determine", "sounds", "like", "with", "and", "only",
    "clip", "recording", "voice", "speaker", "says", "of", "at",
}

# Markers such as [Music], (music), musical-note symbols or standalone sound
# descriptions are removed so the transcript never mentions music or noise.
NON_SPEECH_PATTERNS = [
    re.compile(
        r"\[\s*(?:music|musique|instrumental|instrumental music|background music|"
        r"applause|clapping|cheering|laughter|laughs|chuckles|sighs|coughing|cough|"
        r"sneezes|sniffing|silence|inaudible|indistinct|noise|noises|background|"
        r"beep|beeps|intro|outro|sound|sounds|sound effect|sound effects|audio|"
        r"birds|wind|rain|footsteps|door|phone)[^\]]*\]",
        re.IGNORECASE,
    ),
    re.compile(
        r"\(\s*(?:music|musique|instrumental|background music|applause|clapping|"
        r"cheering|laughter|laughs|silence|inaudible|noise|background|sound effect|"
        r"sound effects)[^\)]*\)",
        re.IGNORECASE,
    ),
    re.compile(r"[♪♫♬♩🎵🎶]+"),
    re.compile(
        r"^\s*(?:music|musique|instrumental|applause|laughter|silence|inaudible|"
        r"background music|sound effect)\s*[.!]?\s*$",
        re.IGNORECASE | re.MULTILINE,
    ),
]


def clean_transcript_text(text):
    """Remove non-speech markers (especially music) and tidy whitespace."""
    if not text:
        return ""

    cleaned = text
    for pattern in NON_SPEECH_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)

    cleaned = re.sub(r"[ \t\u00A0]{2,}", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)

    return cleaned.strip()


# Languages that must be written in a specific (non-Latin) script. When the
# model writes them in the wrong script (Urdu in Devanagari, or any of them in
# Latin letters) the transcript is repaired by rewriting it into the native
# script of the spoken language.
NATIVE_SCRIPT_LANGUAGES = set(NATIVE_SCRIPT_HINTS)


def count_latin_letters(text):
    return len(re.findall(r"[A-Za-z\u00C0-\u024F]", text))


def count_script_letters(text):
    """Count letters that belong to any non-Latin script we track."""
    total = 0
    for pattern in SCRIPT_CHARACTER_RANGES.values():
        total += len(re.findall(pattern, text))
    return total


def is_latin_dominant(text):
    """True when a transcript is written mostly with Latin letters."""
    latin_count = count_latin_letters(text)
    other_script_count = count_script_letters(text)
    total_letters = latin_count + other_script_count
    if total_letters == 0:
        return False
    return latin_count > 0 and latin_count >= total_letters * 0.6


def text_matches_language_script(text, language):
    """
    True when the text is written in the script expected for the language.

    For languages that use the Latin alphabet (or are unknown) there is no
    script constraint, so this returns True.
    """
    expected_script = LANGUAGE_SCRIPT.get(language)
    if not expected_script:
        return True

    expected_count = len(
        re.findall(SCRIPT_CHARACTER_RANGES[expected_script], text)
    )
    latin_count = count_latin_letters(text)
    other_script_count = count_script_letters(text) - expected_count

    relevant = expected_count + latin_count + other_script_count
    if relevant == 0:
        return True

    # The expected script must clearly dominate; otherwise it is the wrong
    # script (for example Urdu written in Devanagari or in Latin letters).
    return expected_count >= relevant * 0.6


def rewrite_transcript_to_native_script(text, language):
    """
    Repair a transcript written in the wrong script (translated, romanized or
    written in a sibling script such as Hindi/Devanagari) by rewriting it into
    the native script of the spoken language. Falls back to the original text
    when the rewrite fails.
    """
    if not text or language not in NATIVE_SCRIPT_LANGUAGES:
        return text

    if text_matches_language_script(text, language):
        return text

    script = NATIVE_SCRIPT_HINTS.get(language, language)
    system_instruction = (
        "You are a verbatim transcriber. You convert text into the native "
        "script of its language without changing a single word, adding any "
        "word, translating, or adding labels."
    )
    prompt = (
        f"The text below is spoken {language} but it was written in the wrong "
        "script (Latin letters or a different language's script such as Hindi).\n\n"
        f"Rewrite it EXACTLY into {script}, keeping every word and its order.\n"
        "Rules: Do not translate. Do not change the vocabulary or word order. "
        "Do not add or remove any word. "
        "Do not add any label, note or sound description. "
        f"The output must be {language} only. "
        "Return only the rewritten text.\n\n"
        f"{text}"
    )

    try:
        result = generate_ai_response(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=0,
            max_output_tokens=max(900, min(8192, len(text) // 3 + 600))
        )
        rewritten = clean_transcript_text((result.get("text") or "").strip())
        if rewritten and text_matches_language_script(rewritten, language):
            return rewritten
    except Exception as error:
        print("[Transcription] Native-script repair failed:", error)

    return text


def resolve_audio_mime(filename, fallback=None):
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return AUDIO_MIME_TYPES.get(extension, fallback or "application/octet-stream")


def detect_audio_language(file_bytes, mime_type):
    """
    Ask the AI to identify the spoken language before transcribing.

    Returns a lowercase language name, or an empty string when the language
    cannot be determined (for example when the clip holds only music).
    """
    for model_name in GEMINI_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                    AUDIO_LANGUAGE_PROMPT,
                ],
                config=_gemini_generation_config(
                    temperature=0,
                    max_output_tokens=128,
                    thinking_level="minimal",
                ),
            )
            raw = (getattr(response, "text", "") or "").strip().lower()
            tokens = re.findall(r"[a-z]+", raw)
            if not tokens:
                continue

            # "no speech" / "none" / "music only" mean there is nothing to transcribe.
            if tokens == ["no"] or "none" in tokens or "silence" in tokens:
                return ""
            if "no" in tokens and "speech" in tokens:
                return ""

            name = ""
            for token in reversed(tokens):
                if token in KNOWN_SPOKEN_LANGUAGES:
                    name = token
                    break
            if not name:
                candidates = [
                    token for token in tokens
                    if token not in LANGUAGE_REPLY_STOPWORDS
                    and token not in NO_SPEECH_TOKENS
                ]
                if len(candidates) == 1:
                    name = candidates[0]

            if not name or name in NO_SPEECH_TOKENS:
                return ""
            return name
        except Exception as error:
            print(f"[Transcription] Language detection failed ({model_name}):", error)

    return ""


def transcribe_with_gemini(file_bytes, mime_type, language_hint=None, filename="audio_upload"):
    """Transcribe with an ordered Gemini fallback chain.

    Small audio files are sent inline. Files larger than 20 MiB are uploaded
    through Gemini Files API first, avoiding oversized inline API requests.
    The same uploaded file is reused across model retries and then deleted.
    """
    last_error = None
    prompt_text = build_transcription_prompt(language_hint)
    uploaded_file = None
    temp_path = None
    contents_audio = None

    try:
        if len(file_bytes) > 20 * 1024 * 1024:
            suffix = os.path.splitext(filename)[1] or ".audio"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(file_bytes)
                temp_path = temp_file.name

            print(
                f"[Transcription] Uploading large file ({len(file_bytes) / (1024 * 1024):.1f} MiB) "
                "to Gemini Files API."
            )
            # Upload by path so the SDK can stream the file instead of placing
            # the full payload into an inline generate_content request.
            uploaded_file = client.files.upload(
                file=temp_path,
                config=types.UploadFileConfig(
                    mime_type=mime_type,
                    display_name=os.path.basename(filename),
                ),
            )
            contents_audio = uploaded_file
        else:
            contents_audio = types.Part.from_bytes(
                data=file_bytes,
                mime_type=mime_type,
            )

        for model_name in GEMINI_MODELS:
            try:
                print(f"[Transcription] Trying Gemini model: {model_name}")
                response = client.models.generate_content(
                    model=model_name,
                    contents=[contents_audio, prompt_text],
                    config=_gemini_generation_config(
                        system_instruction=TRANSCRIPTION_SYSTEM_INSTRUCTION,
                        temperature=0,
                        max_output_tokens=8192,
                    ),
                )
                candidate = (getattr(response, "text", "") or "").strip()
                if candidate:
                    print(f"[Transcription] Gemini succeeded: {model_name}")
                    return candidate
                print(f"[Transcription] Gemini model {model_name} returned an empty transcript; trying next model.")
            except Exception as error:
                last_error = error
                print(f"[Transcription] Gemini model {model_name} failed: {error}")
                continue

        if last_error:
            raise last_error
        return ""
    finally:
        if uploaded_file is not None:
            try:
                client.files.delete(name=uploaded_file.name)
            except Exception as cleanup_error:
                print("[Transcription] Could not delete temporary Gemini file:", cleanup_error)
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError as cleanup_error:
                print("[Transcription] Could not remove temporary upload:", cleanup_error)


def groq_transcription_max_bytes():
    """Groq's per-file upload cap for transcription (25 MB on the free tier)."""
    return int(os.getenv("GROQ_TRANSCRIPTION_MAX_BYTES", str(25 * 1024 * 1024)))


def transcribe_with_groq(file_bytes, filename, mime_type, language_hint=None):
    """Transcribe multilingual audio using Groq Whisper models."""
    if groq_client is None:
        return ""

    # Groq documents a 25 MB maximum upload for its free tier. Skip rather than
    # wasting time retrying a file that cannot fit; Gemini may accept up to 100 MB.
    groq_max_bytes = groq_transcription_max_bytes()
    if len(file_bytes) > groq_max_bytes:
        raise ValueError(
            "This file exceeds the configured Groq transcription upload limit "
            f"({groq_max_bytes // (1024 * 1024)} MB). Gemini accepts up to 100 MB; "
            "use a smaller file or configure a larger eligible Groq limit."
        )

    last_error = None
    prompt_text = build_transcription_prompt(language_hint)
    for model_name in GROQ_TRANSCRIPTION_MODELS:
        try:
            print(f"[Transcription] Trying Groq model: {model_name}")
            transcription = groq_client.audio.transcriptions.create(
                model=model_name,
                file=(filename, io.BytesIO(file_bytes), mime_type),
                prompt=prompt_text[:800],
                temperature=0.0,
            )
            candidate = (getattr(transcription, "text", "") or "").strip()
            if candidate:
                print(f"[Transcription] Groq succeeded: {model_name}")
                return candidate
            last_error = RuntimeError(f"Groq model {model_name} returned an empty transcript")
        except Exception as error:
            last_error = error
            print(f"[Transcription] Groq model {model_name} failed: {error}")

    if last_error:
        raise last_error
    return ""


def transcribe_with_openai(file_bytes, filename, mime_type, language_hint=None):
    """Transcribe audio using OpenAI only when paid fallback is enabled."""
    if openai_client is None:
        return ""
    last_error = None
    prompt_text = build_transcription_prompt(language_hint)

    for model_name in TRANSCRIPTION_MODELS:
        try:
            transcription = openai_client.audio.transcriptions.create(
                model=model_name,
                file=(filename, io.BytesIO(file_bytes), mime_type),
                prompt=prompt_text,
            )
            candidate = (getattr(transcription, "text", "") or "").strip()
            if candidate:
                return candidate
        except Exception as error:
            last_error = error
            print(f"[Transcription] OpenAI model {model_name} failed:", error)

    if last_error:
        raise last_error
    return ""


@app.route("/api/transcribe", methods=["POST", "OPTIONS"])
@require_auth
def transcribe_lecture():
    """Transcribe speech, then reuse the existing text language detector."""
    if request.method == "OPTIONS":
        return ("", 204)

    uploaded_file = request.files.get("file")
    if not uploaded_file or not uploaded_file.filename:
        return jsonify({"success": False, "error": "Choose an audio or video file first."}), 400

    filename = os.path.basename(uploaded_file.filename)
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in TRANSCRIPTION_ALLOWED_EXTENSIONS:
        return jsonify({
            "success": False,
            "error": "Unsupported format. Use MP3, MP4, MPEG, M4A, WAV, WebM, OGG or FLAC."
        }), 400

    try:
        file_bytes = uploaded_file.read(MAX_TRANSCRIPTION_UPLOAD_SIZE + 1)
        if not file_bytes:
            return jsonify({"success": False, "error": "The selected file is empty."}), 400
        if len(file_bytes) > MAX_TRANSCRIPTION_UPLOAD_SIZE:
            return jsonify({
                "success": False,
                "error": "This audio/video file is larger than the 100 MB upload limit."
            }), 413

        mime_type = resolve_audio_mime(filename, uploaded_file.mimetype)

        # Daily transcription quota (audio minutes). Checked before any
        # provider call so an over-quota user never spends API keys.
        audio_minutes = estimate_audio_minutes(file_bytes, extension)
        quota_error = check_transcription_quota(g.firebase_uid, audio_minutes)
        if quota_error is not None:
            return quota_error

        transcript_text = ""
        provider = None
        errors = []

        # Auto-detect mode must not lock every segment to the language
        # detected in the first segment. The transcription prompt supports
        # English + Urdu, Urdu + Arabic, and other language combinations.
        language_hint = (request.form.get("language") or "auto").strip().lower()
        language_hint = re.sub(r"[^a-z ]", "", language_hint).strip()

        if language_hint in {"", "auto", "mixed", "unknown", "none", "no"}:
            audio_language = ""
            hint = None
        elif language_hint in NATIVE_SCRIPT_HINTS or language_hint == "english":
            audio_language = language_hint
            hint = language_hint
        else:
            audio_language = ""
            hint = None

        # Groq Whisper is tried first: it is the most accurate free
        # transcription option and the fastest. Gemini is the fallback
        # (it also handles files over Groq's upload limit). OpenAI
        # transcription is optional and disabled by default.
        # Whisper auto-detects the spoken language, so no Gemini call is
        # needed before the Groq attempt: `hint` is only the caller's
        # explicit language choice, or None in auto mode.
        if not transcript_text and groq_client is not None and len(file_bytes) <= groq_transcription_max_bytes():
            try:
                transcript_text = transcribe_with_groq(file_bytes, filename, mime_type, hint)
                if transcript_text:
                    provider = "Groq"
            except Exception as error:
                errors.append(f"Groq: {error}")

        if not transcript_text:
            try:
                transcript_text = transcribe_with_gemini(file_bytes, mime_type, hint, filename)
                if transcript_text:
                    provider = "Gemini"
            except Exception as error:
                errors.append(f"Gemini: {error}")

        if not transcript_text and openai_client is not None:
            try:
                transcript_text = transcribe_with_openai(file_bytes, filename, mime_type, hint)
                if transcript_text:
                    provider = "OpenAI"
            except Exception as error:
                errors.append(f"OpenAI: {error}")

        if not transcript_text:
            if errors:
                return jsonify({
                    "success": False,
                    "error": "Transcription failed on the server. Check the Vercel function logs for details.",
                    "details": " | ".join(errors)[:400]
                }), 500

            return jsonify({
                "success": False,
                "error": "No speech could be transcribed from this file."
            }), 422

        # Drop non-speech markers such as [Music] so music is never reported.
        transcript_text = clean_transcript_text(transcript_text)

        if not transcript_text:
            return jsonify({
                "success": False,
                "error": "No speech could be transcribed from this file."
            }), 422

        # A model sometimes romanizes or translates non-Latin speech (for
        # example writing Urdu in Latin letters). Rewrite it into the native
        # script of the language that was actually spoken.
        # Only run whole-transcript script repair for an explicitly selected
        # single language. Never rewrite an auto-detected multilingual transcript
        # (for example English + Urdu) into one script.
        if hint and audio_language in NATIVE_SCRIPT_LANGUAGES:
            transcript_text = rewrite_transcript_to_native_script(
                transcript_text, audio_language
            )

        # Reuse the same language detector and normalizer as study materials.
        detected_language = detect_language(transcript_text)
        language = normalize_detected_language(detected_language, transcript_text)

        # If the spoken language uses a non-Latin script (Urdu, Arabic, Hindi,
        # ...) but the detector could not read the script, trust the audio
        # detection so a translated or romanized transcript is still labelled
        # in its true language.
        if audio_language and audio_language in NATIVE_SCRIPT_HINTS and language in {"english", "unknown"}:
            language = audio_language
        elif language == "unknown" and audio_language:
            language = audio_language

        # Only successful transcriptions consume quota.
        record_transcription_usage(g.firebase_uid, audio_minutes)

        return jsonify({
            "success": True,
            "filename": filename,
            "provider": provider,
            "language": language,
            "transcript": transcript_text,
            "characters": len(transcript_text),
            "translated": False
        })
    except Exception as error:
        print("Transcription error:", error)
        return jsonify({
            "success": False,
            "error": "Could not transcribe this file.",
            "details": str(error)[:400]
        }), 500


# ============================================================
# AUTH / CORS DIAGNOSTIC
# ============================================================

@app.route("/api/auth/status", methods=["GET", "OPTIONS"])
@require_auth
def auth_status():
    """
    Authentication is handled by Firebase on the frontend, and the backend
    verifies the Firebase ID token on every /api/* endpoint (except
    /api/test). This endpoint is diagnostic only; it does not create or
    store passwords. A 200 here proves the caller's token verifies.
    """

    if request.method == "OPTIONS":
        return ("", 204)

    return jsonify({
        "success": True,
        "authentication": "Firebase Authentication",
        "backend_auth_required": True,
        "uid": g.firebase_uid,
        "plan": _get_user_plan(g.firebase_uid),
        "message": "Login and signup are handled by Firebase on the frontend. "
                   "Send the Firebase ID token as Authorization: Bearer <idToken>."
    })


# ============================================================
# PROCESS STUDY MATERIAL
# ============================================================

@app.route(
    "/api/material",
    methods=["POST"]
)
@require_auth
@enforce_generation_quota
def process_material():

    try:

        text = ""
        filenames = []
        file_texts = []
        source = None

        # ====================================================
        # MULTIPLE FILE UPLOAD
        # ====================================================

        uploaded_files = request.files.getlist("files")

        # Backward compatibility with the previous single-file
        # frontend, which used the field name "file".
        if not uploaded_files and "file" in request.files:
            uploaded_files = [request.files["file"]]

        if uploaded_files:

            if len(uploaded_files) > 10:
                return jsonify({
                    "success": False,
                    "error": "Please upload a maximum of 10 files at a time."
                }), 400

            # Validate and read uploads first (request streams are not
            # thread-safe), then extract files in parallel. Image OCR is
            # network-bound and document parsing releases enough work to
            # threads that a multi-file selection no longer waits for each
            # file one after another.
            jobs = []
            for file in uploaded_files:
                if not file or file.filename == "":
                    continue

                filename = file.filename
                extension = filename.rsplit(".", 1)[-1].lower()
                if extension not in ALLOWED_EXTENSIONS:
                    return jsonify({
                        "success": False,
                        "error": (
                            f"Unsupported file: {filename}. "
                            "Supported files are PDF, DOCX, PPTX, PNG, JPG, "
                            "JPEG, WEBP, HEIC and HEIF."
                        )
                    }), 400

                file_bytes = file.read()
                if not file_bytes:
                    return jsonify({
                        "success": False,
                        "error": f"The uploaded file is empty: {filename}."
                    }), 400
                if extension in IMAGE_MIME_TYPES and len(file_bytes) > MAX_IMAGE_SIZE:
                    return jsonify({
                        "success": False,
                        "error": (
                            f"Image '{filename}' is too large. "
                            "Please upload an image no larger than 100 MB."
                        )
                    }), 400

                filenames.append(filename)
                jobs.append((filename, extension, file_bytes))

            def extract_one(job):
                filename, extension, file_bytes = job
                if extension in IMAGE_MIME_TYPES:
                    mime_type = IMAGE_MIME_TYPES[extension]
                    image_text = ""
                    last_image_error = None
                    for model_name in GEMINI_MODELS[:2]:
                        try:
                            image_text = extract_image_text(
                                image_bytes=file_bytes,
                                mime_type=mime_type,
                                client=client,
                                model_name=model_name
                            )
                            if image_text:
                                break
                        except Exception as error:
                            last_image_error = error
                            print(f"{model_name} failed for image {filename}: {error}")
                    if not image_text:
                        if last_image_error:
                            raise last_image_error
                        raise RuntimeError(
                            f"Could not extract readable study content from image: {filename}."
                        )
                    return {
                        "filename": filename,
                        "text": image_text.strip(),
                    }

                extracted_text = extract_text(file_bytes, filename) or ""
                return {
                    "filename": filename,
                    "text": extracted_text.strip(),
                }

            if len(jobs) > 1:
                with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as executor:
                    file_texts = list(executor.map(extract_one, jobs))
            elif jobs:
                file_texts = [extract_one(jobs[0])]

            extracted_parts = [
                f"\n\n===== {item['filename']} =====\n\n{item['text']}"
                for item in file_texts
                if item["text"]
            ]

            if not extracted_parts:
                return jsonify({
                    "success": False,
                    "error": "No readable files were selected."
                }), 400

            text = "\n".join(extracted_parts).strip()
            source = "files" if len(filenames) > 1 else "file"

        # ====================================================
        # PASTED TEXT
        # ====================================================

        else:

            data = request.get_json(
                silent=True
            )

            if data:
                text = data.get(
                    "text",
                    ""
                ).strip()
                source = "text"

        # ====================================================
        # CHECK MATERIAL
        # ====================================================

        if not text or not text.strip():
            return jsonify({
                "success": False,
                "error": "Please provide study material."
            }), 400

        text = text.strip()

        # ====================================================
        # DETECT LANGUAGE
        # ====================================================

        detected_language = detect_language(text)

        language = normalize_detected_language(
            detected_language,
            text
        )

        print(f"Detected language: {language}")

        # ====================================================
        # CREATE CHUNKS
        # ====================================================

        chunks = chunk_text(text)

        if not chunks:
            return jsonify({
                "success": False,
                "error": "Could not create text chunks."
            }), 400

        # No remote embedding call is required. Generation requests carry
        # their own extracted text and use fast local retrieval.

        # ====================================================
        # RESPONSE
        # ====================================================

        return jsonify({
            "success": True,
            "source": source,
            "filename": filenames[0] if filenames else None,
            "filenames": filenames,
            "file_count": len(filenames),
            "characters": len(text),
            "language": language,
            "chunks": len(chunks),
            # Send the full bounded material back to the authenticated frontend.
            "materialText": text[:int(os.getenv("MAX_MATERIAL_CHARS", "120000"))],
            # Per-file text lets the frontend cache extraction results, so
            # adding/removing one file does not re-analyse every other file.
            "fileTexts": file_texts
        })

    except Exception as error:

        print(
            "Material processing error:",
            error
        )

        return jsonify({
            "success": False,
            "error": (
                "Could not process the study material. "
                f"{str(error)}"
            )
        }), 500


# ============================================================
# QUIZ QUESTION COUNTS
# ============================================================

def parse_quiz_counts(data):
    """Parse and clamp quiz question counts from a request body.

    Defaults preserve the previous fixed prompt (10 MCQs, 5 short
    questions). Caps protect token usage and keep the request
    predictable: MCQs 1-20, short-answer questions 0-10.
    Non-numeric or missing values fall back to the defaults.
    """

    try:
        mcq_count = int(data.get("mcq_count", 10))
    except (TypeError, ValueError):
        mcq_count = 10
    mcq_count = max(1, min(mcq_count, 20))

    try:
        short_count = int(data.get("short_count", 5))
    except (TypeError, ValueError):
        short_count = 5
    short_count = max(0, min(short_count, 10))

    return mcq_count, short_count


class _ClientError(Exception):
    """A client-facing generation error raised by _prepare_generation
    so both /api/generate and /api/generate-stream answer it
    identically (same message, same status)."""

    def __init__(self, message, status):
        super().__init__(message)
        self.message = message
        self.status = status


def _prepare_generation(data):
    """Validate a /api/generate request body and build the RAG prompt.

    Shared by the non-streaming /api/generate and the streaming
    /api/generate-stream so both paths generate from the exact same
    prompt. Returns (mode, language, prompt, instructions).
    Raises _ClientError for the same 4xx/5xx answers the old
    generate_result used to return inline.
    """
    # ====================================================
    # MODE
    # ====================================================

    mode = data.get(
        "mode",
        "summary"
    )


    allowed_modes = {
        "summary",
        "explain",
        "quiz"
    }


    if mode not in allowed_modes:
        raise _ClientError("Invalid generation mode.", 400)


    # ====================================================
    # QUIZ QUESTION COUNTS
    # ====================================================

    # Only quiz mode uses counts. The frontend asks the user
    # for them before generating; the defaults (10 MCQs, 5
    # short questions) match the previous fixed prompt.
    mcq_count = None
    short_count = None
    short_requirement = None

    if mode == "quiz":
        mcq_count, short_count = parse_quiz_counts(data)

        if short_count > 0:
            short_requirement = (
                f"- Create exactly {short_count} "
                "short-answer questions."
            )
        else:
            short_requirement = (
                "- Do not create any short-answer "
                "questions."
            )


    material = resolve_request_material(data)
    if not material:
        raise _ClientError("Please upload or paste study material first.", 400)

    # ====================================================
    # CHECK MATERIAL
    # ====================================================

    if not material["chunks"]:
        raise _ClientError("Please upload or paste study material first.", 400)


    # ====================================================
    # RAG QUERY
    # ====================================================

    if mode == "summary":

        query = (
            "Find the most important concepts, facts, "
            "definitions, ideas and key points from "
            "this study material."
        )


    elif mode == "explain":

        query = (
            "Find the concepts, definitions, processes "
            "and difficult ideas that should be explained "
            "clearly to a student."
        )


    else:

        query = (
            "Find important concepts, facts, definitions, "
            "processes and ideas that can be used to "
            "create a quiz."
        )


    # ====================================================
    # RETRIEVE
    # ====================================================

    retrieved = retrieve_chunks(

        material["chunks"],

        material["embeddings"],

        query,

        top_k=6
    )


    # ====================================================
    # CONTEXT
    # ====================================================

    context = build_context(
        retrieved
    )


    if not context:
        raise _ClientError("Could not retrieve relevant study material.", 500)


    # ====================================================
    # LANGUAGE
    # ====================================================

    language = material["language"]


    if language == "arabic":

        output_language = """
Arabic only.

The source material is written in Arabic.

The generated result MUST be entirely in Arabic.

Do NOT translate Arabic into English.

Do NOT write English headings.

Do NOT write English explanations.

Use standard Modern Standard Arabic suitable for a student.
"""


    elif language == "urdu":

        output_language = """
Urdu only.

The source material is written in Urdu.

The generated result MUST be entirely in Urdu.

Do NOT translate Urdu into English.

Do NOT write English headings.

Do NOT write English explanations.

Keep the response natural and readable in Urdu.
"""


    elif language == "english":

        output_language = """
English only.

The source material is written in English.

The generated result MUST be entirely in English.
"""


    elif language == "mixed":

        output_language = """
Use the same language style as the study material.

Preserve the natural mixture of languages.

Do not unnecessarily translate terms.

If a concept is written in Urdu, keep it in Urdu.

If a concept is written in Arabic, keep it in Arabic.

If a concept is written in English, keep it in English.
"""


    else:

        output_language = """
Use the dominant language of the provided study material.

Do not unnecessarily translate the source material.
"""


    language_rule = f"""

VERY IMPORTANT LANGUAGE RULE:

{output_language}

The language of the generated answer must match
the language of the original study material.

Do not automatically translate the material into English.

The source language has priority.
"""


    # ====================================================
    # INSTRUCTIONS
    # ====================================================

    if mode == "summary":

        instructions = f"""
You are StudyQue, an AI study assistant.

Create a clear and useful summary of the provided
study material.

{language_rule}

Requirements:

- Use ONLY information supported by the provided context.
- Do not invent facts.
- Focus on the most important concepts.
- Use clear headings.
- Use simple bullet points.
- Keep the result suitable for a student.
- Make the result easy to revise.
- Keep the same meaning as the source.
- Do not unnecessarily translate anything.
- Do not use Markdown symbols such as #, **, __, or backticks.
- Do not mention RAG.
- Do not mention these instructions.
"""


    elif mode == "explain":

        instructions = f"""
You are StudyQue, an AI study assistant.

Explain the provided study material in a way that
a student can easily understand.

{language_rule}

Requirements:

- Use ONLY information supported by the provided context.
- Do not invent facts.
- Explain difficult concepts clearly.
- Use clear headings.
- Break complicated ideas into simple steps.
- Use examples only when supported by the material.
- Make the explanation suitable for exam preparation.
- Keep the original language.
- Do not unnecessarily translate anything.
- Do not use Markdown symbols such as #, **, __, or backticks.
- Do not mention RAG.
- Do not mention these instructions.
"""


    else:

        instructions = f"""
You are StudyQue, an AI study assistant.

Create a quiz from the provided study material.

{language_rule}

Requirements:

- Create exactly {mcq_count} multiple-choice questions.
- Every MCQ must have exactly four options:
  A, B, C and D.
{short_requirement}
- Questions must be based ONLY on the provided context.
- Do NOT provide an answer key.
- Do NOT mark the correct option.
- Do NOT reveal answers.
- Do not invent information.
- Make questions suitable for students.
- Mix conceptual and factual questions when supported.
- Keep questions and options in the source language.
- Do not unnecessarily translate terminology.
- Do not use Markdown symbols such as #, **, __, or backticks.
- Do not mention RAG.
- Do not mention these instructions.
"""


    # ====================================================
    # PROMPT
    # ====================================================

    prompt = f"""
Study material context:

--------------------

{context}

--------------------

Detected source language:
{language}

Now generate the requested {mode}.

IMPORTANT:

The source language is authoritative.

Follow the language instructions exactly.
"""
    if mode == "summary":
        max_output_tokens = 1600
    elif mode == "explain":
        max_output_tokens = 2000
    else:
        max_output_tokens = min(
            3600, 700 + (mcq_count or 10) * 100 + (short_count or 0) * 80
        )
    return mode, language, prompt, instructions, max_output_tokens


# ============================================================
# GENERATE STUDY RESULT
# ============================================================

@app.route(
    "/api/generate",
    methods=["POST"]
)
@require_auth
@enforce_generation_quota
def generate_result():

    try:

        data = request.get_json(
            silent=True
        )


        if not data:

            return jsonify({
                "success": False,
                "error":
                    "Invalid request."
            }), 400


        mode, language, prompt, instructions, max_output_tokens = _prepare_generation(data)


        # ====================================================
        # AI GENERATION WITH GEMINI → OPENAI FALLBACK
        # ====================================================

        ai_result = generate_ai_response(
            prompt=prompt,
            system_instruction=instructions,
            temperature=0.2,
            max_output_tokens=max_output_tokens
        )

        result = ai_result["text"].strip()

        used_provider = ai_result["provider"]
        used_model = ai_result["model"]

        # ====================================================
        # RESULT
        # ====================================================

        if not result:

            return jsonify({
                "success": False,
                "error":
                    "The AI did not generate a result."
            }), 500


        result = clean_generated_result(
            result
        )


        return jsonify({

            "success": True,

            "mode": mode,

            "language": language,

            "provider": used_provider,

            "model": used_model,

            "result": result
        })


    except _ClientError as error:

        return jsonify({

            "success": False,

            "error": error.message

        }), error.status


    except Exception as error:

        print(
            "Generation error:",
            error
        )


        return jsonify({

            "success": False,

            "error": (
                "Could not generate the result. "
                f"{str(error)}"
            )

        }), 500



# ============================================================
# GENERATE STUDY RESULT — STREAMING (SSE)
# ============================================================

@app.route(
    "/api/generate-stream",
    methods=["POST"]
)
@require_auth
@enforce_generation_quota
def generate_result_stream():
    """Stream /api/generate as server-sent events (see
    generate_ai_response_stream for the event framing).

    The stream is primed before the 200 response is returned: the
    first event is pulled here, so a total provider failure still
    answers 500 JSON (and consumes no quota, exactly like the
    non-streaming path) instead of a 200 stream that dies at once.
    The first byte therefore arrives after the first token is
    ready — typically 1-3s on Groq — well inside Vercel's
    25-second first-byte limit.
    """
    try:
        data = request.get_json(silent=True)
        if not data:
            return jsonify({
                "success": False,
                "error": "Invalid request."
            }), 400
        mode, language, prompt, instructions, max_output_tokens = _prepare_generation(data)
    except _ClientError as error:
        return jsonify({
            "success": False,
            "error": error.message,
        }), error.status
    except Exception as error:
        print("Generation error:", error)
        return jsonify({
            "success": False,
            "error": (
                "Could not generate the result. "
                f"{str(error)}"
            ),
        }), 500

    events = generate_ai_response_stream(
        prompt=prompt,
        system_instruction=instructions,
        temperature=0.2,
        mode=mode,
        language=language,
        max_output_tokens=max_output_tokens,
    )
    try:
        first = next(events)
    except StopIteration:
        return jsonify({
            "success": False,
            "error": "The AI did not generate a result.",
        }), 500
    if first.get("type") == "error":
        return jsonify({
            "success": False,
            "error": first.get("message") or "Could not generate the result.",
        }), 500

    def event_stream():
        yield _sse_event(first)
        for event in events:
            yield _sse_event(event)

    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ============================================================
# FLASHCARDS
# ============================================================

@app.route(
    "/api/flashcards",
    methods=["POST"]
)
@require_auth
@enforce_generation_quota
def generate_flashcards():
    """
    Generate concise front/back flashcards from the currently
    processed study material. Uses the same Gemini -> OpenAI
    fallback chain as the rest of the application.
    """

    try:
        data = request.get_json(silent=True) or {}

        try:
            count = int(data.get("count", 10))
        except (TypeError, ValueError):
            count = 10

        # Keep the endpoint predictable and protect token usage.
        count = max(5, min(count, 20))

        material = resolve_request_material(data)
        if not material:
            return jsonify({"success": False, "error": "Please upload or paste study material first."}), 400

        language = material["language"]

        if language == "arabic":
            language_rule = """
Generate every flashcard in Arabic only.
Do not translate the source material into English.
"""
        elif language == "urdu":
            language_rule = """
Generate every flashcard in Urdu only.
Do not translate the source material into English.
"""
        elif language == "english":
            language_rule = """
Generate every flashcard in English only.
"""
        elif language == "mixed":
            language_rule = """
Use the same language style as the study material.
Preserve Urdu, Arabic and English naturally where they
appear in the source.
"""
        else:
            language_rule = """
Use the dominant language of the study material.
Do not unnecessarily translate the source.
"""

        query = (
            "Find the most important concepts, definitions, "
            "facts, processes, relationships and exam-relevant "
            "ideas that can be converted into flashcards."
        )

        retrieved = retrieve_chunks(
            material["chunks"],
            material["embeddings"],
            query,
            top_k=min(8, max(6, count // 2 + 4))
        )

        context = build_context(retrieved, max_chars=12000)

        if not context:
            return jsonify({
                "success": False,
                "error": (
                    "Could not retrieve relevant study material "
                    "for flashcards."
                )
            }), 500

        instructions = f"""
You are StudyQue, an AI study assistant.

Create exactly {count} flashcards from the provided study
material.

{language_rule}

IMPORTANT:
- Use ONLY information supported by the provided context.
- Do not invent facts.
- Do not use outside knowledge.
- Each flashcard must test one important concept.
- The front must be a concise question or prompt.
- The back must be a concise, accurate answer.
- Keep each front and back easy to read.
- Avoid duplicate cards.
- Return ONLY valid JSON.
- Do not use Markdown code fences.
- Do not add commentary before or after the JSON.

Return exactly this structure:

[
  {{
    "front": "Question or prompt",
    "back": "Short answer"
  }}
]
"""

        prompt = f"""
Study material context:

--------------------

{context}

--------------------

Detected source language:
{language}

Generate exactly {count} flashcards.
Return ONLY the JSON array requested above.
"""

        ai_result = generate_ai_response(
            prompt=prompt,
            system_instruction=instructions,
            temperature=0.2,
            max_output_tokens=350 + count * 115
        )

        raw = ai_result["text"].strip()

        # Remove accidental Markdown fences.
        raw = re.sub(
            r"^```(?:json)?\s*",
            "",
            raw,
            flags=re.IGNORECASE
        )
        raw = re.sub(
            r"\s*```$",
            "",
            raw
        ).strip()

        # Extract the JSON array if a model added a small amount
        # of surrounding text.
        start = raw.find("[")
        end = raw.rfind("]")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "The AI returned an invalid flashcard format."
            )

        json_text = raw[start:end + 1]

        import json

        cards = json.loads(json_text)

        if not isinstance(cards, list):
            raise ValueError(
                "The AI did not return a flashcard list."
            )

        cleaned_cards = []

        for card in cards:
            if not isinstance(card, dict):
                continue

            front = str(card.get("front", "")).strip()
            back = str(card.get("back", "")).strip()

            if not front or not back:
                continue

            cleaned_cards.append({
                "front": front,
                "back": back
            })

            if len(cleaned_cards) >= count:
                break

        if len(cleaned_cards) < count:
            raise ValueError(
                "The AI did not generate enough valid flashcards."
            )

        return jsonify({
            "success": True,
            "cards": cleaned_cards,
            "count": len(cleaned_cards),
            "language": language,
            "provider": ai_result["provider"],
            "model": ai_result["model"]
        })

    except Exception as error:
        print("Flashcards error:", error)

        return jsonify({
            "success": False,
            "error": (
                "Could not generate flashcards. "
                f"{str(error)}"
            )
        }), 500


# ============================================================
# MIND MAP
# CONCEPT TREE FROM STUDY MATERIAL
# ============================================================

def extract_json_object(raw_text):
    """Extract one complete JSON object, tolerating fences and trailing commas."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("The AI returned an empty mind map response.")

    candidate = raw_text.strip().lstrip("\ufeff")
    candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
    candidate = re.sub(r"\s*```$", "", candidate).strip()

    # Locate the first object and find its matching closing brace without
    # being confused by braces inside quoted label/detail text.
    start_index = candidate.find("{")
    if start_index < 0:
        raise ValueError("The AI response did not contain a JSON mind map object.")

    depth = 0
    in_string = False
    escaped = False
    end_index = -1
    for index in range(start_index, len(candidate)):
        char = candidate[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                end_index = index + 1
                break

    if end_index < 0:
        raise ValueError("The AI response was incomplete or truncated before the JSON object finished.")

    json_text = candidate[start_index:end_index]
    # Models occasionally add a trailing comma before a closing bracket/brace.
    json_text = re.sub(r",\s*([}\]])", r"\1", json_text)
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as parse_error:
        raise ValueError(
            f"The AI returned malformed JSON near character {parse_error.pos}."
        ) from parse_error

    if isinstance(parsed, dict):
        parsed = parsed.get("mindmap") or parsed.get("tree") or parsed.get("data") or parsed
    if not isinstance(parsed, dict):
        raise ValueError("The AI response did not contain a mind map object.")
    return parsed


def clean_mindmap_tree(raw_tree):
    """Validate and clean an AI-generated mind map tree.

    Enforces the shape the frontend renders: a root topic, at most 8 main
    concepts, at most 4 levels deep, short labels and one short detail line
    per node. Drops empty or malformed branches instead of failing outright,
    but raises ValueError when too little usable structure survives.
    """
    max_depth = 4
    max_children = 8
    max_nodes = 80
    max_label_chars = 80
    max_detail_chars = 160

    node_count = [0]

    def clean_node(raw_node, depth):
        if not isinstance(raw_node, dict):
            return None
        label = str(raw_node.get("label") or raw_node.get("topic") or "").strip()
        if not label:
            return None
        label = label[:max_label_chars]
        detail = str(raw_node.get("detail") or "").strip()
        detail = detail[:max_detail_chars] if detail else ""
        node_count[0] += 1
        if node_count[0] > max_nodes:
            return None
        node = {"label": label}
        if detail:
            node["detail"] = detail
        if depth < max_depth:
            raw_children = raw_node.get("children") or []
            if isinstance(raw_children, list):
                children = []
                for raw_child in raw_children:
                    cleaned_child = clean_node(raw_child, depth + 1)
                    if cleaned_child is not None:
                        children.append(cleaned_child)
                    if len(children) >= max_children:
                        break
                if children:
                    node["children"] = children
        return node

    if not isinstance(raw_tree, dict):
        raise ValueError("The AI did not return a mind map.")

    topic = str(raw_tree.get("topic") or raw_tree.get("label") or "").strip()
    if not topic:
        raise ValueError("The AI did not return a mind map topic.")
    topic = topic[:max_label_chars]

    root = {"topic": topic}
    raw_children = raw_tree.get("children") or []
    if not isinstance(raw_children, list) or not raw_children:
        raise ValueError("The AI did not return any main concepts for the mind map.")

    children = []
    for raw_child in raw_children:
        cleaned_child = clean_node(raw_child, 2)
        if cleaned_child is not None:
            children.append(cleaned_child)
        if len(children) >= max_children:
            break

    if len(children) < 2 or node_count[0] < 5:
        raise ValueError(
            "The AI did not generate enough valid concepts for a mind map. Please try again."
        )

    root["children"] = children
    return root


@app.route(
    "/api/mindmap",
    methods=["POST"]
)
@require_auth
@enforce_generation_quota
def generate_mindmap():
    """
    Generate a concept tree (mind map) from the current study material.
    Returns a strict JSON tree the frontend renders as an interactive map.
    Uses the same Groq -> Gemini -> OpenRouter fallback chain as the rest
    of the application, and counts as one AI generation call.
    """

    try:
        data = request.get_json(silent=True) or {}

        material = resolve_request_material(data)
        if not material:
            return jsonify({"success": False, "error": "Please upload or paste study material first."}), 400

        language = material["language"]

        if language == "arabic":
            language_rule = """
Generate every label and detail in Arabic only.
Do not translate the source material into English.
"""
        elif language == "urdu":
            language_rule = """
Generate every label and detail in Urdu only.
Do not translate the source material into English.
"""
        elif language == "english":
            language_rule = """
Generate every label and detail in English only.
"""
        elif language == "mixed":
            language_rule = """
Use the same language style as the study material.
Preserve Urdu, Arabic and English naturally where they
appear in the source.
"""
        else:
            language_rule = """
Use the dominant language of the study material.
Do not unnecessarily translate the source.
"""

        query = (
            "Find the main topics, subtopics, key concepts, "
            "definitions, processes and relationships that "
            "structure this study material."
        )

        retrieved = retrieve_chunks(
            material["chunks"],
            material["embeddings"],
            query,
            top_k=7
        )

        context = build_context(retrieved, max_chars=10500)

        if not context:
            return jsonify({
                "success": False,
                "error": (
                    "Could not retrieve relevant study material "
                    "for a mind map."
                )
            }), 500

        instructions = f"""
You are StudyQue, an AI study assistant.

Create a mind map (concept tree) from the provided study
material.

{language_rule}

IMPORTANT:
- Use ONLY information supported by the provided context.
- Do not invent facts.
- Do not use outside knowledge.
- The central topic is the main subject of the material.
- Create 6 to 8 main concepts directly under the central topic.
- Each main concept may have up to 4 sub-concepts.
- Sub-concepts may have up to 3 of their own children.
- Keep the tree at most 4 levels deep including the central topic.
- Every label must be short: a few words only.
- Each node may have one short "detail" line (one sentence at most).
- Do not repeat the same concept in different branches.
- Return ONLY valid JSON.
- Do not use Markdown code fences.
- Do not add commentary before or after the JSON.

Return exactly this structure:

{{
  "topic": "Central topic of the lecture",
  "children": [
    {{
      "label": "Main concept",
      "detail": "One short supporting line",
      "children": [
        {{
          "label": "Sub-concept",
          "detail": "One short supporting line",
          "children": [
            {{ "label": "Smaller idea" }}
          ]
        }}
      ]
    }}
  ]
}}
"""

        prompt = f"""
Study material context:

--------------------

{context}

--------------------

Detected source language:
{language}

Generate the mind map for this study material.
Return ONLY the JSON object requested above.
"""

        # One corrective retry handles occasional provider formatting
        # without changing the requested structure.
        last_parse_error = None
        ai_result = None
        mindmap = None
        for attempt in range(2):
            request_prompt = prompt if attempt == 0 else (
                prompt + "\n\nIMPORTANT: Your previous response was not valid complete JSON. "
                "Return a complete JSON object only. Escape quotation marks inside strings, "
                "do not use trailing commas, and include the full tree with 6 to 8 main concepts."
            )
            ai_result = generate_ai_response(
                prompt=request_prompt,
                system_instruction=instructions,
                temperature=0.1 if attempt else 0.2,
                max_output_tokens=1900
            )
            raw = ai_result.get("text", "") if isinstance(ai_result, dict) else str(ai_result)
            try:
                parsed = extract_json_object(raw)
                mindmap = clean_mindmap_tree(parsed)
                if mindmap:
                    break
            except (ValueError, TypeError) as parse_error:
                last_parse_error = parse_error
                if attempt == 1:
                    raise ValueError(
                        "The AI could not produce a valid mind map format after retry. Please try generating the mind map again."
                    ) from parse_error

        if not mindmap:
            raise ValueError(
                str(last_parse_error) if isinstance(last_parse_error, ValueError)
                else "The AI did not generate a valid mind map. Please try again."
            )

        return jsonify({
            "success": True,
            "mindmap": mindmap,
            "language": language,
            "provider": ai_result["provider"],
            "model": ai_result["model"]
        })

    except Exception as error:
        print("Mind map error:", error)

        return jsonify({
            "success": False,
            "error": (
                str(error) if isinstance(error, ValueError)
                else "Could not generate the mind map. Please try again."
            )
        }), 500


# ============================================================
# TEST CONCEPTS
# TIMED MULTIPLE-CHOICE EXAM FROM STUDY MATERIAL
# ============================================================

@app.route(
    "/api/test-concepts",
    methods=["POST"]
)
@require_auth
@enforce_generation_quota
def generate_test_concepts():
    """
    Generate a timed 30-question MCQ exam from the current study material.
    The frontend handles the timer and scoring so the correct answers are
    never exposed to the browser until the test is finished.
    """

    try:
        data = request.get_json(silent=True) or {}

        try:
            count = int(data.get("count", 30))
        except (TypeError, ValueError):
            count = 30

        # A smaller default produces results faster and uses fewer tokens.
        count = max(5, min(count, 20))
        material = resolve_request_material(data)
        if not material:
            return jsonify({"success": False, "error": "Please upload or paste study material first."}), 400

        language = material.get("language", "english")

        language_rule = {
            "arabic": "Generate all questions and options in Arabic.",
            "urdu": "Generate all questions and options in Urdu.",
            "english": "Generate all questions and options in English.",
            "mixed": "Use the dominant language of the study material and preserve important terminology.",
        }.get(
            language,
            "Use the dominant language of the study material."
        )

        query = (
            "Find important concepts, definitions, facts, processes, "
            "relationships and exam-relevant details across the study "
            "material that can be tested with multiple-choice questions."
        )

        retrieved = retrieve_chunks(
            material["chunks"],
            material["embeddings"],
            query,
            top_k=min(12, max(8, count // 2 + 2))
        )

        context = build_context(retrieved, max_chars=18000)

        if not context:
            return jsonify({
                "success": False,
                "error": "Could not retrieve study material for the test."
            }), 500

        instructions = f"""
You are StudyQue's exam generator.

Create exactly {count} high-quality multiple-choice questions from ONLY
THE PROVIDED STUDY MATERIAL.

{language_rule}

Rules:
- Every question must be answerable from the provided material.
- Do not use outside knowledge.
- Each question must have exactly four options.
- Exactly one option must be correct.
- Avoid duplicate questions.
- Cover different concepts from the material where possible.
- Mix conceptual, factual, application and comparison questions when supported.
- Do not reveal the answer in the question text.
- Return ONLY valid JSON.
- Do not use Markdown code fences.
- Do not add explanations before or after the JSON.

Return exactly this structure:
[
  {{
    "question": "Question text",
    "options": ["Option A", "Option B", "Option C", "Option D"],
    "answer": "Option A"
  }}
]
"""

        prompt = f"""
Study material context:

--------------------
{context}
--------------------

Detected source language: {language}

Generate exactly {count} exam questions now.
Return ONLY the requested JSON array.
"""

        import json

        def extract_json_array(raw_text):
            """Extract one complete JSON array, tolerating fences and trailing commas."""
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError("The AI returned an empty test response.")

            candidate = raw_text.strip().lstrip("\ufeff")
            candidate = re.sub(r"^```(?:json)?\s*", "", candidate, flags=re.IGNORECASE)
            candidate = re.sub(r"\s*```$", "", candidate).strip()

            # Locate the first array and find its matching closing bracket without
            # being confused by brackets inside quoted question/option text.
            start_index = candidate.find("[")
            if start_index < 0:
                raise ValueError("The AI response did not contain a JSON question array.")

            depth = 0
            in_string = False
            escaped = False
            end_index = -1
            for index in range(start_index, len(candidate)):
                char = candidate[index]
                if in_string:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == '"':
                        in_string = False
                    continue
                if char == '"':
                    in_string = True
                elif char == "[":
                    depth += 1
                elif char == "]":
                    depth -= 1
                    if depth == 0:
                        end_index = index + 1
                        break

            if end_index < 0:
                raise ValueError("The AI response was incomplete or truncated before the JSON array finished.")

            json_text = candidate[start_index:end_index]
            # Models occasionally add a trailing comma before a closing bracket/brace.
            json_text = re.sub(r",\s*([}\]])", r"\1", json_text)
            try:
                parsed = json.loads(json_text)
            except json.JSONDecodeError as parse_error:
                raise ValueError(
                    f"The AI returned malformed JSON near character {parse_error.pos}."
                ) from parse_error

            if isinstance(parsed, dict):
                parsed = parsed.get("questions") or parsed.get("items") or parsed.get("data")
            if not isinstance(parsed, list):
                raise ValueError("The AI response did not contain a list of questions.")
            return parsed

        # One corrective retry handles occasional provider formatting/truncation
        # without changing the requested exam size or exposing parser internals.
        last_parse_error = None
        ai_result = None
        questions = []
        for attempt in range(2):
            request_prompt = prompt if attempt == 0 else (
                prompt + "\n\nIMPORTANT: Your previous response was not valid complete JSON. "
                "Return a complete JSON array only. Escape quotation marks inside strings, "
                "do not use trailing commas, and include all requested questions."
            )
            ai_result = generate_ai_response(
                prompt=request_prompt,
                system_instruction=instructions,
                temperature=0.1 if attempt else 0.2,
                max_output_tokens=500 + count * 155
            )
            raw = ai_result.get("text", "") if isinstance(ai_result, dict) else str(ai_result)
            try:
                questions = extract_json_array(raw)
                if questions:
                    break
                raise ValueError("The AI returned an empty question list.")
            except (ValueError, TypeError) as parse_error:
                last_parse_error = parse_error
                if attempt == 1:
                    raise ValueError(
                        "The AI could not produce a valid test format after retry. Please try generating the test again."
                    ) from parse_error

        cleaned_questions = []
        seen = set()

        for item in questions:
            if not isinstance(item, dict):
                continue

            question = str(item.get("question", "")).strip()
            options = item.get("options", [])
            answer = str(
                item.get("answer", item.get("correct_answer", item.get("correct", "")))
            ).strip()

            if not question or not isinstance(options, list) or len(options) != 4:
                continue

            options = [
                str(option.get("text", option.get("value", ""))).strip()
                if isinstance(option, dict) else str(option).strip()
                for option in options
            ]
            if answer.upper() in {"A", "B", "C", "D"}:
                answer = options[ord(answer.upper()) - ord("A")]

            if any(not option for option in options):
                continue

            if len(set(options)) != 4 or answer not in options:
                continue

            key = question.casefold()
            if key in seen:
                continue

            seen.add(key)
            cleaned_questions.append({
                "question": question,
                "options": options,
                "answer": answer
            })

            if len(cleaned_questions) >= count:
                break

        if len(cleaned_questions) < min(5, count):
            raise ValueError(
                "The AI response did not contain enough valid multiple-choice questions. Please try again."
            )

        # One minute per question gives a predictable exam duration.
        duration_seconds = len(cleaned_questions) * 60

        return jsonify({
            "success": True,
            "questions": cleaned_questions,
            "count": len(cleaned_questions),
            "duration_seconds": duration_seconds,
            "language": language,
            "provider": ai_result["provider"],
            "model": ai_result["model"]
        })

    except Exception as error:
        print("Test concepts error:", error)

        return jsonify({
            "success": False,
            "error": (
                str(error) if isinstance(error, ValueError)
                else "Could not generate the Test concepts exam. Please try again."
            )
        }), 500


# ============================================================
# AI CHATBOT
# ASK QUESTIONS FROM UPLOADED MATERIAL
# ============================================================

@app.route(
    "/api/chat",
    methods=["GET", "POST", "OPTIONS"],
    strict_slashes=False
)
@require_auth
@enforce_generation_quota
def chat_with_material():

    # GET is intentionally supported as a deployment diagnostic.
    # Open /api/chat in the browser after deployment; a JSON response
    # proves that the Vercel deployment contains this route.
    if request.method == "GET":
        return jsonify({
            "success": True,
            "message": "StudyQue chatbot endpoint is running.",
            "endpoint": "/api/chat",
            "method": "POST"
        })

    if request.method == "OPTIONS":
        return ("", 204)

    try:

        data = request.get_json(
            silent=True
        ) or {}


        question = str(
            data.get("question", "")
        ).strip()


        if not question:

            return jsonify({
                "success": False,
                "error":
                    "Please enter a question."
            }), 400


        material = resolve_request_material(data)
        if not material:
            return jsonify({"success": False, "error": "Please upload or paste study material before using the chatbot."}), 400


        # ====================================================
        # CHAT HISTORY
        # ====================================================

        history = data.get(
            "history",
            []
        )


        if not isinstance(history, list):

            history = []


        # Keep only the most recent messages

        history = history[-8:]


        # ====================================================
        # RETRIEVE RELEVANT CHUNKS
        # ====================================================

        retrieved = retrieve_chunks(

            material["chunks"],

            material["embeddings"],

            question,

            top_k=5
        )


        context = build_context(
            retrieved
        )


        if not context:

            return jsonify({
                "success": False,
                "error": (
                    "I could not retrieve relevant "
                    "information from your study material."
                )
            }), 500


        # ====================================================
        # LANGUAGE
        # ====================================================

        language = material["language"]


        if language == "arabic":

            output_language = """
Answer in Arabic.

The study material is Arabic.

Do not unnecessarily translate the answer into English.
"""


        elif language == "urdu":

            output_language = """
Answer in Urdu.

The study material is Urdu.

Do not unnecessarily translate the answer into English.
"""


        elif language == "english":

            output_language = """
Answer in English.

The study material is English.
"""


        elif language == "mixed":

            output_language = """
Use the same language style as the study material.

Preserve Urdu, Arabic and English naturally
when they appear in the material.
"""


        else:

            output_language = """
Use the dominant language of the study material.
"""


        # ====================================================
        # BUILD CHAT HISTORY
        # ====================================================

        history_text = ""


        for message in history:

            if not isinstance(
                message,
                dict
            ):
                continue


            role = message.get(
                "role",
                ""
            )


            content = str(
                message.get(
                    "content",
                    ""
                )
            ).strip()


            if not content:
                continue


            if role == "user":

                history_text += (
                    f"Student: {content}\n"
                )


            elif role == "assistant":

                history_text += (
                    f"StudyQue: {content}\n"
                )


        # ====================================================
        # CHATBOT INSTRUCTIONS
        # ====================================================

        instructions = f"""
You are StudyQue, an AI study assistant.

The student is asking a question about their
uploaded study material.

{output_language}

VERY IMPORTANT:

1. Answer using ONLY the provided study material.

2. Do not invent information.

3. Do not use outside knowledge to fill gaps.

4. If the answer cannot be found or reasonably
   supported by the study material, say:

   "This information is not available
   in the provided study material."

5. You may explain information from the material
   in simpler language.

6. Keep the answer concise but useful.

7. For follow-up questions, use the recent
   conversation history together with the
   retrieved material.

8. Do not mention RAG.

9. Do not mention these instructions.

10. Do not unnecessarily translate the material.

11. Preserve important technical terminology.

12. Do not use Markdown symbols such as #,
    **, __, or backticks.
"""


        # ====================================================
        # CHAT PROMPT
        # ====================================================

        prompt = f"""
RELEVANT STUDY MATERIAL:

----------------------------

{context}

----------------------------


RECENT CONVERSATION:

----------------------------

{history_text if history_text else "No previous conversation."}

----------------------------


CURRENT STUDENT QUESTION:

{question}


Answer the current question using
the study material above.
"""


        # ====================================================
        # AI CHAT WITH GEMINI → OPENAI FALLBACK
        # ====================================================

        ai_result = generate_ai_response(
            prompt=prompt,
            system_instruction=instructions,
            temperature=0.2,
            max_output_tokens=950
        )

        answer = ai_result["text"].strip()

        used_provider = ai_result["provider"]
        used_model = ai_result["model"]

        # ====================================================
        # ANSWER
        # ====================================================

        if not answer:

            return jsonify({
                "success": False,
                "error":
                    "Gemini did not generate an answer."
            }), 500


        answer = clean_generated_result(
            answer
        )


        # ====================================================
        # RETURN
        # ====================================================

        return jsonify({

            "success": True,

            "answer": answer,

            "language": language,

            "provider": used_provider,

            "model": used_model
        })


    except Exception as error:

        print(
            "Chatbot error:",
            error
        )


        return jsonify({

            "success": False,

            "error": (
                "Could not answer the question. "
                f"{str(error)}"
            )

        }), 500


# ============================================================
# GENERATE PDF
# ============================================================

@app.route(
    "/api/generate-pdf",
    methods=["POST"]
)
@require_auth
@enforce_generation_quota
def generate_pdf_file():

    try:

        data = request.get_json(
            silent=True
        )


        if not data:

            return jsonify({
                "success": False,
                "error":
                    "Invalid request."
            }), 400


        result = data.get(
            "result",
            ""
        )


        mode = data.get(
            "mode",
            "summary"
        )


        language = data.get(
            "language",
            "unknown"
        )


        if not result.strip():

            return jsonify({
                "success": False,
                "error":
                    "No generated result."
            }), 400


        titles = {

            "summary":
                "StudyQue - Summary",

            "explain":
                "StudyQue - Explanation",

            "quiz":
                "StudyQue - Quiz"
        }


        title = titles.get(
            mode,
            "StudyQue"
        )


        pdf_buffer = generate_pdf(
            title,
            result
        )


        return send_file(

            pdf_buffer,

            mimetype="application/pdf",

            as_attachment=True,

            download_name=(
                f"studyque_{mode}.pdf"
            )
        )


    except Exception as error:

        print(
            "PDF error:",
            error
        )


        return jsonify({

            "success": False,

            "error": (
                "Could not generate PDF. "
                f"{str(error)}"
            )

        }), 500


# ============================================================
# AI ORAL EXAM
# ============================================================
@app.route("/api/oral-exam", methods=["POST"])
@require_auth
@enforce_generation_quota
def oral_exam():
    """Voice-only oral exam. The hidden reference answer stays server-side."""
    import json
    import uuid

    def parse_json(raw):
        """Parse a JSON object returned by an AI provider safely."""
        if isinstance(raw, dict):
            parsed = raw
        else:
            if not isinstance(raw, str):
                raise ValueError("The AI returned an unexpected response type.")

            cleaned = raw.strip()
            cleaned = re.sub(
                r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE
            )
            cleaned = re.sub(r"\s*```$", "", cleaned).strip()

            first_brace = cleaned.find("{")
            last_brace = cleaned.rfind("}")
            if first_brace < 0 or last_brace <= first_brace:
                raise ValueError("The AI returned an invalid oral-exam format.")

            parsed = json.loads(cleaned[first_brace:last_brace + 1])

        if not isinstance(parsed, dict):
            raise ValueError("The AI response must be a JSON object.")
        return parsed

    request_material = None

    def oral_context(query):
        """Use the material supplied with the current request."""
        if not request_material:
            raise ValueError("Please upload or paste study material first.")
        chunks = request_material["chunks"]
        retrieved = retrieve_chunks(chunks, [], query, top_k=min(6, len(chunks)))
        return build_context(retrieved, max_chars=9000)

    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Invalid request body. Expected a JSON object."
            }), 400

        action = str(data.get("action", "start")).strip().lower()
        request_material = resolve_request_material(data)
        if not request_material:
            return jsonify({"success": False, "error": "Please upload or paste study material first."}), 400

        language = request_material.get("language", "english")
        total_questions = 10
        language_rule = {
            "urdu": "Ask and evaluate in Urdu only.",
            "arabic": "Ask and evaluate in Arabic only.",
            "english": "Ask and evaluate in English only.",
            "mixed": "Use the same natural language style as the study material."
        }.get(language, "Use the dominant language of the study material.")

        if action == "start":
            context = oral_context(
                "Find important concepts, definitions, facts, processes, and "
                "exam-relevant ideas for short oral questions."
            )
            instructions = f"""You are StudyQue conducting a short oral exam.
{language_rule}
Create ONE short, clear oral question from the provided study material. Use ONLY the material. Do not use outside knowledge. Return ONLY JSON: {{"question":"short question","reference_answer":"short correct answer"}}"""

            ai_result = generate_ai_response(
                prompt=(
                    f"STUDY MATERIAL:\n{context}\n\n"
                    "Generate the first oral-exam question."
                ),
                system_instruction=instructions,
                temperature=0.2,
                max_output_tokens=550
            )
            ai_text = ai_result.get("text") if isinstance(ai_result, dict) else ai_result
            item = parse_json(ai_text)
            question = str(item.get("question", "")).strip()
            reference_answer = str(item.get("reference_answer", "")).strip()

            if not question or not reference_answer:
                raise ValueError("The AI did not return a valid oral-exam question.")

            session_id = str(uuid.uuid4())
            oral_exam_sessions[session_id] = {
                "language": language,
                "question_number": 1,
                "total_questions": total_questions,
                "score": 0,
                "question": question,
                "reference_answer": reference_answer
            }
            return jsonify({
                "success": True,
                "session_id": session_id,
                "question": question,
                "question_number": 1,
                "total_questions": total_questions,
                "language": language
            })

        if action != "evaluate":
            return jsonify({
                "success": False,
                "error": "Invalid oral-exam action."
            }), 400

        session_id = str(data.get("session_id", "")).strip()
        answer = str(data.get("answer", "")).strip()
        session = oral_exam_sessions.get(session_id)

        if not session:
            return jsonify({
                "success": False,
                "error": "The oral-exam session has expired. Please start a new test."
            }), 400

        if not answer:
            return jsonify({
                "success": False,
                "error": "No spoken answer was detected."
            }), 400

        # One provider call evaluates the answer AND prepares the next
        # question. This used to be two sequential AI calls, so every oral
        # answer waited for evaluation, then waited again for generation.
        current_number = session["question_number"]
        is_final_question = current_number >= session["total_questions"]
        context = oral_context(
            f"Find information relevant to this oral-exam question: {session['question']}. "
            "Also find another important concept or fact for a different short oral question."
        )
        evaluation_instructions = f"""You are evaluating a student's spoken answer in an oral exam.
{language_rule}
Use ONLY the study material. Compare the student's answer with the reference answer and accept different wording when meaning is correct. Do not punish minor transcription or grammar differences when meaning is correct.
{"This is the final question, so next_question and next_reference_answer must be empty strings." if is_final_question else "Also generate ONE short oral question from the study material, different from the previous question, with its short reference answer."}
Return ONLY JSON: {{"correct":true,"feedback":"Very short feedback starting with Correct or Incorrect.","score":1,"next_question":"short question or empty","next_reference_answer":"short correct answer or empty"}}. score must be 1 or 0."""
        evaluation_prompt = (
            f"STUDY MATERIAL:\n{context}\n\n"
            f"QUESTION:\n{session['question']}\n\n"
            f"REFERENCE ANSWER:\n{session['reference_answer']}\n\n"
            f"STUDENT SPOKEN ANSWER:\n{answer}"
        )
        evaluation_result = generate_ai_response(
            prompt=evaluation_prompt,
            system_instruction=evaluation_instructions,
            temperature=0.1,
            max_output_tokens=750
        )
        evaluation_text = (
            evaluation_result.get("text")
            if isinstance(evaluation_result, dict)
            else evaluation_result
        )
        evaluation = parse_json(evaluation_text)
        correct = bool(evaluation.get("correct", False))
        feedback = str(
            evaluation.get("feedback", "Correct." if correct else "Incorrect.")
        ).strip()
        next_question = str(evaluation.get("next_question", "")).strip()
        next_reference_answer = str(
            evaluation.get("next_reference_answer", "")
        ).strip()

        if not is_final_question and (not next_question or not next_reference_answer):
            raise ValueError("The AI did not return a valid next oral question.")

        session["score"] += 1 if correct else 0

        if is_final_question:
            score = session["score"]
            total = session["total_questions"]
            oral_exam_sessions.pop(session_id, None)
            return jsonify({
                "success": True,
                "completed": True,
                "correct": correct,
                "feedback": feedback,
                "score": score,
                "total_questions": total,
                "final_message": f"Oral test complete. You scored {score} out of {total}."
            })

        next_number = current_number + 1
        session.update(
            question_number=next_number,
            question=next_question,
            reference_answer=next_reference_answer
        )
        return jsonify({
            "success": True,
            "completed": False,
            "correct": correct,
            "feedback": feedback,
            "score": session["score"],
            "question_number": next_number,
            "total_questions": session["total_questions"],
            "next_question": next_question,
            "language": session["language"]
        })

    except Exception as error:
        print("Oral exam error:", repr(error))
        return jsonify({
            "success": False,
            "error": f"Could not process the oral exam. {str(error)}"
        }), 500


# ============================================================
# ============================================================
# USER FEEDBACK EMAIL (Resend API)
# Configure RESEND_API_KEY, FEEDBACK_TO_EMAIL, RESEND_FROM_EMAIL in Vercel.
# ============================================================

@app.route("/api/feedback", methods=["POST", "OPTIONS"])
@require_auth
@enforce_feedback_limit
def submit_feedback():
    if request.method == "OPTIONS":
        return ("", 204)

    data = request.get_json(silent=True) or {}
    feedback_type = str(data.get("type", "General feedback")).strip()
    message = str(data.get("message", "")).strip()
    sender_name = str(data.get("name", "StudyQue user")).strip()[:120]

    if feedback_type not in {"Suggestion", "Bug report", "General feedback"}:
        feedback_type = "General feedback"
    if len(message) > 3000:
        return jsonify({"success": False, "error": "Feedback must be 3000 characters or fewer."}), 400

    api_key = (os.getenv("RESEND_API_KEY") or "").strip()
    destination = (os.getenv("FEEDBACK_TO_EMAIL") or "").strip()
    sender = (os.getenv("RESEND_FROM_EMAIL") or "StudyQue <onboarding@resend.dev>").strip()

    if not api_key or not destination or not sender:
        missing = [
            name for name, value in (
                ("RESEND_API_KEY", api_key),
                ("FEEDBACK_TO_EMAIL", destination),
                ("RESEND_FROM_EMAIL", sender),
            ) if not value
        ]
        app.logger.error("Feedback email configuration missing variables: %s", ", ".join(missing))
        return jsonify({"success": False, "error": "Feedback email service is not configured. Check the Vercel environment variables."}), 503

    email_text = (
        "New feedback submitted through StudyQue.\n\n"
        f"Type: {feedback_type}\n"
        f"Name: {sender_name or 'StudyQue user'}\n\n"
        f"Feedback:\n{message}\n"
    )
    payload = {
        "from": sender,
        "to": [destination],
        "subject": f"StudyQue feedback: {feedback_type}",
        "text": email_text,
    }

    req = urllib.request.Request(
        "https://api.resend.com/emails",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "StudyQue"
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            response.read()
        return jsonify({"success": True, "message": "Feedback sent successfully."}), 200
    except urllib.error.HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        # Keep the provider's detailed response in server logs, never log the API key.
        app.logger.error("Resend rejected feedback email (HTTP %s): %s", error.code, details[:1000])
        return jsonify({
            "success": False,
            "error": f"Resend rejected the email (HTTP {error.code}). Check the Vercel function logs for details.",
        }), 502
    except Exception:
        app.logger.exception("Feedback email delivery failed before Resend confirmed acceptance.")
        return jsonify({"success": False, "error": "We could not reach the email service. Check the Vercel function logs and try again."}), 502


# ============================================================
# BILLING — STRIPE SCAFFOLDING (Phase 2, FREE-ONLY for now)
# ============================================================
# The product is free-only until the owner wires up a Stripe account.
# These endpoints exist so payments can be switched on later WITHOUT a
# code change: set STRIPE_SECRET_KEY, STRIPE_PRICE_PRO_MONTHLY and
# STRIPE_WEBHOOK_SECRET in Vercel and the same code starts working.
# Until then every call fails closed with 503 and NO Stripe call is made.
# No key, price ID or webhook secret is ever hardcoded.
#
#   POST /api/billing/checkout   (auth required) creates a Stripe Checkout
#                                session for the Pro monthly price.
#   POST /api/billing/webhook    (no auth — Stripe calls it) verifies the
#                                Stripe signature and sets users/{uid}
#                                `plan` ("pro"/"free") + stripeCustomerId.

_BILLING_NOT_CONFIGURED_MESSAGE = (
    "Billing is not configured. Set STRIPE_SECRET_KEY, "
    "STRIPE_PRICE_PRO_MONTHLY and STRIPE_WEBHOOK_SECRET in the hosting "
    "environment to enable paid plans."
)


def _billing_not_configured_response():
    return jsonify({"success": False, "error": _BILLING_NOT_CONFIGURED_MESSAGE}), 503


def _set_user_plan(uid, plan, stripe_customer_id=None):
    """Write the user's plan (and Stripe customer id) to Firestore.

    Returns True on success, False when Firestore is unavailable or the
    write fails. Never raises — callers decide how to respond.
    """
    if not FIREBASE_AUTH_ENABLED or _FIRESTORE_CLIENT is None:
        print("[Billing] Firestore unavailable; cannot store plan for user.")
        return False
    try:
        data = {"plan": plan}
        if stripe_customer_id:
            data["stripeCustomerId"] = stripe_customer_id
        if firebase_firestore is not None:
            data["planUpdatedAt"] = firebase_firestore.SERVER_TIMESTAMP
        _FIRESTORE_CLIENT.collection("users").document(uid).set(data, merge=True)
        # A plan change must be visible to quota checks immediately, not
        # after the 60s plan cache expires.
        _plan_cache.pop(uid, None)
        return True
    except Exception as error:
        print(f"[Billing] Failed to store plan for user ({error})")
        return False


def _find_uid_by_stripe_customer(stripe_customer_id):
    """Find a Firebase uid by its stored stripeCustomerId, or None."""
    if not FIREBASE_AUTH_ENABLED or _FIRESTORE_CLIENT is None:
        return None
    try:
        query = (
            _FIRESTORE_CLIENT.collection("users")
            .where("stripeCustomerId", "==", stripe_customer_id)
            .limit(1)
            .stream()
        )
        for doc in query:
            return doc.id
    except Exception as error:
        print(f"[Billing] Stripe-customer lookup failed ({error})")
    return None


@app.route("/api/newsletter", methods=["POST", "OPTIONS"])
@enforce_newsletter_limit
def subscribe_newsletter():
    """Public newsletter signup: no auth (signed-out visitors subscribe
    from the welcome page). Validates the address, caps signups per IP
    per hour, and stores it in Firestore via Admin SDK (bypasses the
    client rules, so no rules publish is needed). Same address twice
    is still a success — never leak whether an address is subscribed.
    """
    if request.method == "OPTIONS":
        return ("", 204)

    if not FIREBASE_AUTH_ENABLED or _FIRESTORE_CLIENT is None:
        return jsonify({
            "success": False,
            "error": "Newsletter signup is not available right now. Try again later.",
        }), 503

    data = request.get_json(silent=True) or {}
    email = str(data.get("email", "")).strip().lower()
    if len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email or ""):
        return jsonify({"success": False, "error": "Enter a valid email address."}), 400

    doc_id = hashlib.sha256(email.encode("utf-8")).hexdigest()
    try:
        _FIRESTORE_CLIENT.collection("newsletter_subscribers").document(doc_id).set(
            {
                "email": email,
                "subscribed_at": datetime.now(timezone.utc),
                "source": "website",
            },
            merge=True,
        )
    except Exception as error:
        app.logger.error("Newsletter signup failed (%s)", error)
        return jsonify({"success": False, "error": "Could not save your signup. Try again later."}), 500
    return jsonify({"success": True, "message": "Subscribed."}), 200


_newsletter_last_send_at = 0.0


def _newsletter_unsubscribe_token(email):
    secret = (os.getenv("NEWSLETTER_SECRET") or os.getenv("RESEND_API_KEY") or "").strip()
    return hashlib.sha256(f"{email}|{secret}".encode("utf-8")).hexdigest()[:32]


def _newsletter_subscribers():
    docs = _FIRESTORE_CLIENT.collection("newsletter_subscribers").stream()
    emails = []
    for doc in docs:
        data = doc.to_dict() or {}
        email = str(data.get("email", "")).strip().lower()
        if email:
            emails.append(email)
    return sorted(set(emails))


@app.route("/api/newsletter/subscribers", methods=["GET", "OPTIONS"])
@require_auth
@require_owner
def list_newsletter_subscribers():
    """Owner-only: how many people are on the newsletter list."""
    if request.method == "OPTIONS":
        return ("", 204)
    if not FIREBASE_AUTH_ENABLED or _FIRESTORE_CLIENT is None:
        return jsonify({"success": False, "error": "Newsletter storage is not available right now."}), 503
    try:
        emails = _newsletter_subscribers()
    except Exception as error:
        app.logger.error("Newsletter subscriber list failed (%s)", error)
        return jsonify({"success": False, "error": "Could not load subscribers."}), 500
    return jsonify({"success": True, "count": len(emails), "subscribers": emails}), 200


@app.route("/api/newsletter/send", methods=["POST", "OPTIONS"])
@require_auth
@require_owner
def send_newsletter():
    """Owner-only: email every subscriber via Resend.

    One email per subscriber so each unsubscribe link is personal.
    A 10-minute cooldown stops accidental double-sends. Note: with
    Resend's onboarding@resend.dev test sender, Resend only delivers
    to the account owner's own address — sending to real subscribers
    needs a verified domain in Resend + RESEND_FROM_EMAIL on it.
    """
    global _newsletter_last_send_at
    if request.method == "OPTIONS":
        return ("", 204)
    if not FIREBASE_AUTH_ENABLED or _FIRESTORE_CLIENT is None:
        return jsonify({"success": False, "error": "Newsletter storage is not available right now."}), 503

    data = request.get_json(silent=True) or {}
    subject = str(data.get("subject", "")).strip()
    body = str(data.get("body", "")).strip()
    if not subject or len(subject) > 200:
        return jsonify({"success": False, "error": "Add a subject (200 characters or fewer)."}), 400
    if not body or len(body) > 20000:
        return jsonify({"success": False, "error": "Add a message (20000 characters or fewer)."}), 400

    api_key = (os.getenv("RESEND_API_KEY") or "").strip()
    sender = (os.getenv("RESEND_FROM_EMAIL") or "StudyQue <onboarding@resend.dev>").strip()
    if not api_key:
        return jsonify({"success": False, "error": "Email sending is not configured. Set RESEND_API_KEY in Vercel."}), 503

    now = time.monotonic()
    wait = 600 - (now - _newsletter_last_send_at)
    if _newsletter_last_send_at and wait > 0:
        minutes = max(1, int(wait // 60) + 1)
        return jsonify({"success": False, "error": f"A newsletter was sent recently. Wait about {minutes} minute(s) before sending another."}), 409

    try:
        emails = _newsletter_subscribers()
    except Exception as error:
        app.logger.error("Newsletter subscriber list failed (%s)", error)
        return jsonify({"success": False, "error": "Could not load subscribers."}), 500
    if not emails:
        return jsonify({"success": False, "error": "No subscribers yet — nobody to send to."}), 400

    base_url = (os.getenv("BACKEND_PUBLIC_URL") or "https://study-flow-ai-backend.vercel.app").strip().rstrip("/")
    sent = 0
    failures = []
    for email in emails:
        token = _newsletter_unsubscribe_token(email)
        unsubscribe_url = f"{base_url}/api/newsletter/unsubscribe?email={urllib.parse.quote(email)}&token={token}"
        text = (
            f"{body}\n\n"
            "—\n"
            "You're receiving this because you subscribed on StudyQue.\n"
            f"Unsubscribe: {unsubscribe_url}\n"
        )
        payload = {"from": sender, "to": [email], "subject": subject, "text": text}
        req = urllib.request.Request(
            "https://api.resend.com/emails",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "StudyQue",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as response:
                response.read()
            sent += 1
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            app.logger.error("Newsletter send to %s rejected (HTTP %s): %s", email, error.code, details[:500])
            failures.append(f"{email}: Resend rejected it (HTTP {error.code})")
        except Exception as error:
            app.logger.error("Newsletter send to %s failed (%s)", email, error)
            failures.append(f"{email}: could not send")

    if sent:
        _newsletter_last_send_at = time.monotonic()
    return jsonify({
        "success": sent > 0,
        "sent": sent,
        "failed": len(failures),
        "total": len(emails),
        "errors": failures[:5],
        "message": f"Sent to {sent} of {len(emails)} subscriber(s).",
    }), 200


@app.route("/api/newsletter/unsubscribe", methods=["GET"])
def unsubscribe_newsletter():
    """Public unsubscribe link from the email footer (token-checked)."""
    email = (request.args.get("email") or "").strip().lower()
    token = (request.args.get("token") or "").strip()
    page = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>StudyQue newsletter</title></head>"
        "<body style=\"font-family:system-ui,sans-serif;background:#f7f7fd;color:#0f172a;"
        "display:flex;min-height:100vh;align-items:center;justify-content:center;margin:0;padding:24px\">"
        "<main style=\"max-width:420px;text-align:center\">"
        "<h1 style=\"font-size:24px\">{heading}</h1><p>{message}</p>"
        "<p><a href=\"https://study-flow-ai-lac.vercel.app\" style=\"color:#4f46e5\">Back to StudyQue</a></p>"
        "</main></body></html>"
    )
    if not email or token != _newsletter_unsubscribe_token(email):
        return Response(page.format(heading="Link not valid", message="This unsubscribe link is not valid. If you keep getting emails, contact us from the About page."), status=400, mimetype="text/html")
    if not FIREBASE_AUTH_ENABLED or _FIRESTORE_CLIENT is None:
        return Response(page.format(heading="Try again later", message="Unsubscribe is not available right now. Please try again later."), status=503, mimetype="text/html")
    try:
        doc_id = hashlib.sha256(email.encode("utf-8")).hexdigest()
        _FIRESTORE_CLIENT.collection("newsletter_subscribers").document(doc_id).delete()
    except Exception as error:
        app.logger.error("Newsletter unsubscribe failed (%s)", error)
        return Response(page.format(heading="Try again later", message="We could not unsubscribe you just now. Please try again later."), status=500, mimetype="text/html")
    return Response(page.format(heading="You're unsubscribed", message="You will not receive the StudyQue newsletter anymore."), status=200, mimetype="text/html")


@app.route("/api/billing/checkout", methods=["POST", "OPTIONS"])
@require_auth
def create_billing_checkout():
    """Create a Stripe Checkout session for the Pro monthly plan.

    Only works when STRIPE_SECRET_KEY and STRIPE_PRICE_PRO_MONTHLY are
    both set; otherwise 503 with no Stripe call. The frontend does not
    call this while the product is free-only.
    """
    if request.method == "OPTIONS":
        return ("", 204)

    secret_key = (os.getenv("STRIPE_SECRET_KEY") or "").strip()
    price_id = (os.getenv("STRIPE_PRICE_PRO_MONTHLY") or "").strip()
    if not _STRIPE_IMPORTED or not secret_key or not price_id:
        return _billing_not_configured_response()

    data = request.get_json(silent=True) or {}
    success_url = str(data.get("success_url") or "").strip()
    cancel_url = str(data.get("cancel_url") or "").strip()
    if not success_url:
        success_url = "https://study-flow-ai-lac.vercel.app/dashboard?billing=success"
    if not cancel_url:
        cancel_url = "https://study-flow-ai-lac.vercel.app/dashboard?billing=cancelled"

    try:
        stripe_lib.api_key = secret_key
        session = stripe_lib.checkout.Session.create(
            mode="subscription",
            line_items=[{"price": price_id, "quantity": 1}],
            success_url=success_url,
            cancel_url=cancel_url,
            client_reference_id=g.firebase_uid,
            metadata={"firebase_uid": g.firebase_uid},
            subscription_data={"metadata": {"firebase_uid": g.firebase_uid}},
        )
    except Exception as error:
        app.logger.error("Stripe Checkout session creation failed: %s", error)
        return jsonify({
            "success": False,
            "error": "Could not start checkout. Check the Vercel function logs and try again.",
        }), 502
    return jsonify({
        "success": True,
        "checkout_url": session.url,
        "session_id": session.id,
    }), 200


@app.route("/api/billing/webhook", methods=["POST"])
def stripe_webhook():
    """Handle Stripe webhook events. Called by Stripe, not by users, so
    this endpoint intentionally has NO Firebase auth — instead the
    Stripe signature is verified with STRIPE_WEBHOOK_SECRET.

    503 "billing is not configured" when the webhook secret is unset;
    400 on a missing/bad signature. On checkout.session.completed /
    customer.subscription.updated / customer.subscription.deleted the
    user's plan is set to "pro" / "free" in Firestore.
    """
    webhook_secret = (os.getenv("STRIPE_WEBHOOK_SECRET") or "").strip()
    if not _STRIPE_IMPORTED or not webhook_secret:
        return _billing_not_configured_response()

    payload = request.get_data(as_text=False)
    signature = request.headers.get("Stripe-Signature") or ""
    if not signature:
        return jsonify({"success": False, "error": "Missing Stripe signature."}), 400
    try:
        event = stripe_lib.Webhook.construct_event(payload, signature, webhook_secret)
    except ValueError:
        return jsonify({"success": False, "error": "Invalid webhook payload."}), 400
    except Exception as error:
        # stripe.error.SignatureVerificationError (and any other
        # verification failure) must read as a bad signature, not a
        # server error — Stripe must not retry a forged event.
        print(f"[Billing] Webhook signature verification failed ({error})")
        return jsonify({"success": False, "error": "Invalid Stripe signature."}), 400

    event_type = (event or {}).get("type") or ""
    event_data = (event or {}).get("data") or {}
    stripe_object = event_data.get("object") or {}
    if not isinstance(stripe_object, dict):
        return jsonify({"success": True, "received": True}), 200

    uid = None
    plan = None
    stripe_customer_id = stripe_object.get("customer") or None

    if event_type == "checkout.session.completed":
        metadata = stripe_object.get("metadata") or {}
        uid = metadata.get("firebase_uid") or stripe_object.get("client_reference_id")
        plan = "pro"
    elif event_type == "customer.subscription.updated":
        metadata = stripe_object.get("metadata") or {}
        uid = metadata.get("firebase_uid")
        status = str(stripe_object.get("status") or "").lower()
        plan = "pro" if status in {"active", "trialing"} else "free"
    elif event_type == "customer.subscription.deleted":
        metadata = stripe_object.get("metadata") or {}
        uid = metadata.get("firebase_uid")
        plan = "free"
    else:
        # Unhandled event type: acknowledge so Stripe does not retry.
        return jsonify({"success": True, "received": True}), 200

    if not uid and stripe_customer_id:
        uid = _find_uid_by_stripe_customer(stripe_customer_id)
    if not uid:
        print(f"[Billing] Webhook {event_type}: no Firebase uid found; ignoring.")
        return jsonify({"success": True, "received": True}), 200

    if not _set_user_plan(uid, plan, stripe_customer_id):
        # Stripe retries on non-2xx, so a failed Firestore write must
        # not be acknowledged — the plan update will be retried.
        return jsonify({
            "success": False,
            "error": "Could not store the plan update. Stripe will retry.",
        }), 500
    return jsonify({"success": True, "received": True}), 200


# ============================================================

# API 404 HANDLER
# ============================================================

@app.errorhandler(404)
def api_not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({
            "success": False,
            "error": "API endpoint not found.",
            "path": request.path,
            "hint": "Redeploy the latest app.py on Vercel and verify /api/chat exists."
        }), 404

    return error


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
