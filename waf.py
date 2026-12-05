"""Application-level Web Application Firewall (WAF) for StudyQue.

This is deliberately conservative: it inspects request metadata, the URL,
selected headers, content type, and declared body size. It does NOT scan
study-material JSON bodies for words such as SQL/XSS examples, because those
are legitimate educational content for this product.
"""

from dataclasses import dataclass
import re
from urllib.parse import unquote


@dataclass(frozen=True)
class WafDecision:
    allowed: bool
    rule: str = ""
    status: int = 403
    message: str = "Request blocked by the StudyQue WAF."
    high_confidence: bool = False


ALLOWED_METHODS = {"GET", "HEAD", "POST", "OPTIONS"}
MULTIPART_PATHS = {"/api/material", "/api/transcribe"}
ORIGIN_EXEMPT_PATHS = {"/api/billing/webhook"}

BODY_LIMITS = {
    "/api/billing/checkout": 16 * 1024,
    "/api/billing/webhook": 1024 * 1024,
    "/api/feedback": 64 * 1024,
    "/api/newsletter": 16 * 1024,
    "/api/newsletter/send": 64 * 1024,
    "/api/oral-exam": 1024 * 1024,
    "/api/chat": 2 * 1024 * 1024,
    "/api/generate": 2 * 1024 * 1024,
    "/api/generate-stream": 2 * 1024 * 1024,
    "/api/flashcards": 2 * 1024 * 1024,
    "/api/mindmap": 2 * 1024 * 1024,
    "/api/test-concepts": 2 * 1024 * 1024,
    "/api/generate-pdf": 4 * 1024 * 1024,
    "/api/material": 105 * 1024 * 1024,
    "/api/transcribe": 105 * 1024 * 1024,
}
DEFAULT_JSON_BODY_LIMIT = 4 * 1024 * 1024

SCANNER_PATH_PREFIXES = (
    "/.aws",
    "/.env",
    "/.git",
    "/.svn",
    "/actuator",
    "/adminer",
    "/administrator",
    "/cgi-bin",
    "/phpmyadmin",
    "/server-status",
    "/vendor/",
    "/wp-admin",
    "/wp-content",
    "/wp-includes",
    "/wp-login",
    "/xmlrpc.php",
)
SCANNER_PATH_EXACT = {
    "/.env",
    "/admin",
    "/config.php",
    "/login.php",
    "/phpinfo.php",
    "/xmlrpc.php",
}
BLOCKED_EXTENSIONS = (
    ".asp",
    ".aspx",
    ".bak",
    ".cgi",
    ".ini",
    ".jsp",
    ".log",
    ".php",
    ".sh",
    ".sql",
)
SCANNER_USER_AGENTS = (
    "acunetix",
    "gobuster",
    "hydra",
    "masscan",
    "netsparker",
    "nikto",
    "nmap",
    "sqlmap",
    "wpscan",
    "zgrab",
)
ATTACK_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"<\s*script\b",
        r"\bjavascript\s*:",
        r"\bdata\s*:\s*text/html",
        r"\bon(?:error|load|click|mouseover)\s*=",
        r"\bunion\s+(?:all\s+)?select\b",
        r"\binformation_schema\b",
        r"\bpg_sleep\s*\(",
        r"\bsleep\s*\(\s*\d",
        r"\bbenchmark\s*\(",
        r"\bxp_cmdshell\b",
        r"\bwaitfor\s+delay\b",
        r"/etc/passwd\b",
        r"\b(?:boot|win)\.ini\b",
        r"\$\{\s*jndi\s*:",
        r";\s*(?:cat|ls|id|whoami|curl|wget)\b",
        r"\|\s*(?:cat|ls|id|whoami|curl|wget|bash|sh)\b",
        r"`\s*(?:cat|ls|id|whoami|curl|wget)\b",
    )
)
AUTHORIZATION_RE = re.compile(r"^Bearer [A-Za-z0-9._~+/=-]{20,8192}$")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _decode_repeated(value):
    decoded = value or ""
    for _ in range(3):
        next_value = unquote(decoded)
        if next_value == decoded:
            break
        decoded = next_value
    return decoded


def _blocked(rule, status=403, message=None, high_confidence=False):
    return WafDecision(
        allowed=False,
        rule=rule,
        status=status,
        message=message or "Request blocked by the StudyQue WAF.",
        high_confidence=high_confidence,
    )


def inspect_request(
    *,
    method,
    path,
    query_string,
    headers,
    content_length,
    origin_allowed,
):
    """Return a WafDecision for one Flask request.

    ``headers`` is a case-insensitive mapping. ``origin_allowed`` is the
    application's existing CORS origin validator.
    """

    method = (method or "").upper()
    raw_path = path or "/"
    raw_query = query_string or ""
    decoded_path = _decode_repeated(raw_path).replace("\\", "/")
    decoded_query = _decode_repeated(raw_query)
    normalized_path = re.sub(r"/+", "/", decoded_path).lower()
    if len(normalized_path) > 1:
        normalized_path = normalized_path.rstrip("/")

    if method not in ALLOWED_METHODS:
        return _blocked("method_not_allowed", 405, high_confidence=True)

    if len(raw_path) > 2048 or len(raw_query) > 4096:
        return _blocked("url_too_long", 414)
    if CONTROL_RE.search(decoded_path) or CONTROL_RE.search(decoded_query):
        return _blocked("control_character", 400, high_confidence=True)
    if (
        normalized_path == ".."
        or "/../" in f"{normalized_path}/"
        or normalized_path.startswith("../")
    ):
        return _blocked("path_traversal", 403, high_confidence=True)

    if normalized_path in SCANNER_PATH_EXACT or any(
        normalized_path == prefix or normalized_path.startswith(f"{prefix}/")
        for prefix in SCANNER_PATH_PREFIXES
    ):
        return _blocked("scanner_path", 403, high_confidence=True)
    if normalized_path.endswith(BLOCKED_EXTENSIONS):
        return _blocked("scanner_extension", 403, high_confidence=True)

    user_agent = headers.get("User-Agent") or ""
    referer = headers.get("Referer") or headers.get("Referrer") or ""
    cookie = headers.get("Cookie") or ""
    if len(user_agent) > 1024 or len(referer) > 4096 or len(cookie) > 8192:
        return _blocked("header_too_large", 431)
    if any(scanner in user_agent.lower() for scanner in SCANNER_USER_AGENTS):
        return _blocked("scanner_user_agent", 403, high_confidence=True)

    inspected_text = "\n".join(
        (decoded_path, decoded_query, user_agent, referer)
    )
    if any(pattern.search(inspected_text) for pattern in ATTACK_PATTERNS):
        return _blocked("attack_signature", 403, high_confidence=True)

    if raw_query:
        pairs = raw_query.split("&")
        if len(pairs) > 50:
            return _blocked("too_many_query_parameters", 400)
        for pair in pairs:
            name, _, value = pair.partition("=")
            if len(name) > 128 or len(value) > 2048:
                return _blocked("query_parameter_too_large", 414)

    if headers.get("X-HTTP-Method-Override") or headers.get(
        "X-HTTP-Method"
    ):
        return _blocked("method_override", 400, high_confidence=True)

    transfer_encoding = (headers.get("Transfer-Encoding") or "").lower()
    if transfer_encoding and transfer_encoding != "chunked":
        return _blocked("bad_transfer_encoding", 400, high_confidence=True)
    if transfer_encoding and content_length is not None:
        return _blocked("ambiguous_body_framing", 400, high_confidence=True)

    authorization = headers.get("Authorization")
    if authorization and not AUTHORIZATION_RE.fullmatch(authorization.strip()):
        return _blocked("malformed_authorization", 401)

    origin = headers.get("Origin")
    if (
        origin
        and normalized_path not in ORIGIN_EXEMPT_PATHS
        and method in {"POST", "OPTIONS"}
        and not origin_allowed(origin)
    ):
        return _blocked("origin_not_allowed", 403)

    if method in {"GET", "HEAD"} and (content_length or 0) > 0:
        return _blocked("get_with_body", 400)

    if method == "POST" and normalized_path.startswith("/api/"):
        content_type = (headers.get("Content-Type") or "").lower()
        media_type = content_type.split(";", 1)[0].strip()
        if normalized_path in MULTIPART_PATHS:
            if media_type != "multipart/form-data":
                return _blocked("content_type_not_allowed", 415)
        elif media_type != "application/json" and not media_type.endswith(
            "+json"
        ):
            return _blocked("content_type_not_allowed", 415)

        limit = BODY_LIMITS.get(normalized_path, DEFAULT_JSON_BODY_LIMIT)
        if content_length is not None and content_length > limit:
            return _blocked(
                "body_too_large",
                413,
                "Request body is too large for this endpoint.",
            )

    return WafDecision(allowed=True)
