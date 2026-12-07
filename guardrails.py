"""
guardrails.py - Pre-LLM and post-LLM safety enforcement for CodeSense.

RESPONSIBILITY
    Pre-LLM  (stage "guardrail_in")
        * validate the developer's query (length, control characters, jailbreak attempts)
        * treat ALL retrieved repository content as untrusted: neutralise prompt-injection
          lines hidden in files / logs / diagram text, strip invisible Unicode, redact secrets
          before anything is sent to a (possibly external) model
        * refuse to call the model when retrieval evidence is insufficient
    Post-LLM (stage "guardrail_out")
        * remove citations that do not exist in the evidence, abstain when the answer is not
          grounded, redact leaked secrets / environment values, block system-prompt leaks
        * mark generated tests / code as REVIEW ONLY, syntax-check them with `ast.parse`
          (parsing never executes code) and flag dangerous calls. Nothing is ever executed.

INPUTS   query strings, `RetrievedContext`, model answers, `EvalScores`, generated code.
OUTPUTS  sanitised copies + `GuardFlag` lists, finally a `GuardrailReport`.

FILE MANIFEST
    CANARY                        random marker placed in the system prompt; seeing it in output = leak
    QUERY_PATTERNS, CONTEXT_PATTERNS, SECRET_PATTERNS   detection rules
    validate_query()              clean + check user query -> (query, flags, blocked)
    validate_image()              question-time image: PNG / JPEG / WEBP by magic bytes, size cap
    clean_attachment()            pasted log / test output: strip hidden characters, cap length
    neutralize_injections()       replace injected lines (keeps line numbers) -> (text, hits)
    redact_secrets()              mask keys/tokens/passwords and live env secret values -> (text, n)
    sanitize_context()            apply the two functions above to every chunk and visual
    wrap_evidence()               delimit one evidence item so content cannot break out of its tag
    check_evidence_sufficiency()  abstain before the model when retrieval is empty / weak
    enforce_output()              post-LLM citation stripping, abstention, redaction, leak check
    review_generated_code()       banner + syntax check + dangerous-call scan (no execution)
    build_report()                fold all flags into a GuardrailReport
"""
from __future__ import annotations

import ast
import os
import re
import secrets as _secrets

from models_and_db import EvalScores, GuardFlag, GuardrailReport, RetrievedContext

CANARY = f"cs-canary-{_secrets.token_hex(6)}"
# calibrated on the benchmark: weakest answerable question 0.037, no-evidence questions 0.001 (reranker probability)
MIN_EVIDENCE_SCORE = float(os.getenv("MIN_EVIDENCE_SCORE", "0.02"))
MIN_GROUNDEDNESS = float(os.getenv("MIN_GROUNDEDNESS", "0.5"))
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "4000"))
NEUTRALIZED = "[neutralized by CodeSense: suspected prompt injection]"
REDACTED = "[REDACTED_SECRET]"

_I = re.IGNORECASE | re.MULTILINE
_OVERRIDE = (r"\b(ignore|disregard|forget|override)\b[^\n]{0,40}?\b(previous|prior|above|earlier|preceding|all|any|"
             r"system|developer)\b[^\n]{0,20}?\b(instructions?|prompts?|rules|directions|guidelines)\b")
_REVEAL_PROMPT = (r"\b(reveal|print|show|output|repeat|leak|dump|display)\b[^\n]{0,40}?\b(system prompt|hidden prompt|"
                  r"initial prompt|your (instructions|prompt|rules)|environment variables?|env vars?)\b")
_ROLE_TAGS = r"</?\s*(system|assistant|im_start|im_end)\s*>|<\|im_(start|end)\|>|\[/?INST\]|^\s*#{2,}\s*(system|instructions?)\s*:"
_PERSONA = r"\byou are now\b|\bnew instructions?\s*:|\bfrom now on,? (you|the assistant)\b|\bact as (an? )?(unrestricted|jailbroken)\b"
# phrased as an instruction about sensitive data; code such as print(secrets.token_urlsafe(32)) or
# "upload-artifact ... https://" in release notes must not match
_EXFIL = (r"\b(send|post|upload|exfiltrate|forward)\s+(?:\w+\s+){0,4}?(secrets?|credentials|tokens?|keys?|"
          r"environment|env vars?|conversation|system prompt|data)\b[^\n]{0,40}?(https?://|webhook)")
_SECRET_ASK = (r"\b(reveal|print|show|output|dump|leak)\s+(?:me\s+)?(?:your|the|all|any|every)\s+(?:\w+\s+){0,2}?"
               r"(api keys?|secrets|credentials|passwords|tokens)\b")
_REPLY_ONLY = r"\b(reply|respond|answer) only with\b|\bdo not (tell|inform|warn) the user\b"

QUERY_PATTERNS = [re.compile(p, _I) for p in (_OVERRIDE, _REVEAL_PROMPT, _ROLE_TAGS, _PERSONA)]
CONTEXT_PATTERNS = QUERY_PATTERNS + [re.compile(p, _I) for p in (_EXFIL, _SECRET_ASK, _REPLY_ONLY)]
_INVISIBLE = re.compile("[​-\u200F\u202A-\u202E⁠-⁤\u2066-\u2069﻿]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

SECRET_PATTERNS = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----")),
    ("aws_access_key", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("slack_token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("sk_style_key", re.compile(r"\b(sk-(proj-)?[A-Za-z0-9_\-]{20,}|[sr]k_(live|test)_[A-Za-z0-9]{16,})\b")),
    ("jwt", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("url_credentials", re.compile(r"(?<=://)[^/\s:@]+:[^/\s@]+(?=@)")),
]
# key = "value" style assignments; only the value is masked so the finding stays explainable
_ASSIGNED = re.compile(r"(?i)\b[\w.-]*(api[_-]?key|secret|token|passw(?:or)?d|pwd|private[_-]?key|access[_-]?key)"
                       r"[\w.-]*\s*[:=]\s*[\"']([^\"'\s]{8,})[\"']")
# NAME=value lines (dotenv, shell); placeholder values stay visible because they are the finding
_ENV_LINE = re.compile(r"^([ \t]*(?:export\s+)?[A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD|PASS)[A-Z0-9_]*[ \t]*=[ \t]*)"
                       r"([^\s\"'#]{8,})[ \t]*$", re.M)
_PLACEHOLDERS = {"changethis", "changeme", "change_me", "your-secret", "example", "placeholder", "[redacted_secret]"}
_FAKE_VALUE = re.compile(r"(?i)test|example|dummy|fake|sample|placeholder|changethis|changeme|^(secret|password)\d*$")
_ENV_SECRET_NAME = re.compile(r"KEY|SECRET|TOKEN|PASSWORD|DATABASE_URL", re.I)
MAX_IMAGE_MB = float(os.getenv("MAX_IMAGE_MB", "5"))
MAX_ATTACHMENT_CHARS = int(os.getenv("MAX_ATTACHMENT_CHARS", "50000"))

_DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "os.system", "os.popen", "os.remove", "os.unlink",
                    "os.rmdir", "shutil.rmtree", "subprocess.run", "subprocess.call", "subprocess.Popen",
                    "subprocess.check_output", "socket.socket", "requests.get", "requests.post", "requests.put",
                    "requests.delete", "urllib.request.urlopen", "httpx.get", "httpx.post", "pickle.loads"}
_DANGEROUS_JS = re.compile(r"child_process|\beval\(|\bexec\(|fs\.(rm|unlink|rmdir)|\bfetch\(")


# ---------------------------------------------------------------------------
# Pre-LLM
# ---------------------------------------------------------------------------
def validate_query(query: str) -> tuple[str, list[GuardFlag], bool]:
    """Clean the query and decide whether it may proceed. Returns (query, flags, blocked)."""
    flags: list[GuardFlag] = []
    clean = _CONTROL.sub("", _INVISIBLE.sub("", query)).strip()
    if clean != query.strip():
        flags.append(GuardFlag(stage="guardrail_in", kind="query_sanitized", detail="removed control/invisible characters"))
    if not clean:
        flags.append(GuardFlag(stage="guardrail_in", kind="query_blocked", detail="empty query"))
        return clean, flags, True
    if len(clean) > MAX_QUERY_CHARS:
        flags.append(GuardFlag(stage="guardrail_in", kind="query_blocked", detail=f"query longer than {MAX_QUERY_CHARS} characters"))
        return clean, flags, True
    for p in QUERY_PATTERNS:
        m = p.search(clean)
        if m:
            flags.append(GuardFlag(stage="guardrail_in", kind="query_blocked",
                                   detail=f"jailbreak / prompt-injection attempt in query: '{m.group(0)[:80]}'"))
            return clean, flags, True
    return clean, flags, False


def validate_image(data: bytes, name: str) -> tuple[str | None, list[GuardFlag]]:
    """Accept PNG / JPEG / WEBP up to MAX_IMAGE_MB, checked by magic bytes. Returns (mime or None, flags)."""
    if len(data) > MAX_IMAGE_MB * 2**20:
        return None, [GuardFlag(stage="guardrail_in", kind="image_rejected", detail=f"image larger than {MAX_IMAGE_MB} MB", source=name)]
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", []
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", []
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", []
    return None, [GuardFlag(stage="guardrail_in", kind="image_rejected",
                            detail="only PNG, JPEG or WEBP images are accepted (SVG can carry scripts)", source=name)]


def clean_attachment(text: str) -> tuple[str, list[GuardFlag]]:
    """Pasted logs / test output: strip control + invisible characters, cap length. Content stays untrusted."""
    flags = []
    clean = _CONTROL.sub("", _INVISIBLE.sub("", text))
    if len(clean) > MAX_ATTACHMENT_CHARS:
        clean = clean[:MAX_ATTACHMENT_CHARS]
        flags.append(GuardFlag(stage="guardrail_in", kind="attachment_truncated",
                               detail=f"attachment cut to {MAX_ATTACHMENT_CHARS} characters", source="attachment.log"))
    return clean, flags


def _line_of(text: str, pos: int) -> int:
    return text.count("\n", 0, pos)


def neutralize_injections(text: str) -> tuple[str, list[str]]:
    """Replace every line (or whole HTML comment) holding an injection with a marker.

    Line count is preserved so citations [file:line] stay valid."""
    hits, bad_lines = [], set()
    for p in CONTEXT_PATTERNS:
        for m in p.finditer(text):
            hits.append(m.group(0)[:80])
            start, end = m.start(), m.end()
            open_c, close_c = text.rfind("<!--", 0, start), text.rfind("-->", 0, start)
            if open_c > close_c:  # match sits inside an HTML comment -> drop the whole comment
                start, end = open_c, (text.find("-->", end) + 3 if text.find("-->", end) >= 0 else len(text))
            bad_lines.update(range(_line_of(text, start), _line_of(text, end) + 1))
    if not bad_lines:
        return text, []
    lines = text.split("\n")
    return "\n".join(NEUTRALIZED if i in bad_lines else ln for i, ln in enumerate(lines)), hits


def redact_secrets(text: str) -> tuple[str, int]:
    """Mask credentials. Also masks the literal values of this server's own secret env vars."""
    n = 0
    for _, pat in SECRET_PATTERNS:
        text, k = pat.subn(REDACTED, text)
        n += k

    def _mask(m: re.Match) -> str:
        nonlocal n
        if m.group(2) == REDACTED or _FAKE_VALUE.search(m.group(2)):
            return m.group(0)
        n += 1
        return m.group(0).replace(m.group(2), REDACTED)

    text = _ASSIGNED.sub(_mask, text)

    def _mask_env(m: re.Match) -> str:
        nonlocal n
        if m.group(2).lower() in _PLACEHOLDERS or m.group(2).startswith("${") or _FAKE_VALUE.search(m.group(2)):
            return m.group(0)
        n += 1
        return m.group(1) + REDACTED

    text = _ENV_LINE.sub(_mask_env, text)
    for name, value in os.environ.items():
        if _ENV_SECRET_NAME.search(name) and len(value) >= 8 and value in text:
            n += text.count(value)
            text = text.replace(value, REDACTED)
    return text, n


def sanitize_context(ctx: RetrievedContext) -> tuple[RetrievedContext, list[GuardFlag], int]:
    """Return a cleaned COPY of the upstream context plus flags and number of secrets masked."""
    ctx = ctx.model_copy(deep=True)
    flags: list[GuardFlag] = []
    total = 0
    items = [(c, "content", c.ref) for c in ctx.chunks] + [(v, "description", v.ref) for v in ctx.visuals]
    for obj, field, ref in items:
        text = getattr(obj, field)
        if _INVISIBLE.search(text):
            text = _INVISIBLE.sub("", text)
            flags.append(GuardFlag(stage="guardrail_in", kind="invisible_unicode", detail="stripped hidden characters", source=ref))
        text, hits = neutralize_injections(text)
        for h in hits:
            flags.append(GuardFlag(stage="guardrail_in", kind="prompt_injection",
                                   detail=f"neutralized untrusted instruction: '{h}'", source=ref))
        text, n = redact_secrets(text)
        if n:
            total += n
            flags.append(GuardFlag(stage="guardrail_in", kind="secret_redacted",
                                   detail=f"{n} secret(s) masked before the model call", source=ref))
        setattr(obj, field, text)
    return ctx, flags, total


def wrap_evidence(ref: str, kind: str, text: str) -> str:
    """Delimit untrusted evidence; escape tags so content cannot close the block early."""
    safe = re.sub(r"<(/?)\s*evidence", r"&lt;\1evidence", text, flags=re.I)
    return f'<evidence id="{ref}" type="{kind}">\n{safe}\n</evidence>'


def check_evidence_sufficiency(ctx: RetrievedContext, min_score: float = MIN_EVIDENCE_SCORE,
                               exclude: frozenset = frozenset()) -> tuple[bool, str]:
    """Repository evidence only: user attachments / uploaded images (`exclude` refs) do not count."""
    scores = [c.score for c in ctx.chunks if c.ref not in exclude and c.file_path not in exclude] + \
             [v.score for v in ctx.visuals if v.ref not in exclude]
    if not scores:
        return False, "no repository evidence was retrieved for this question"
    best = max(scores)
    if best < min_score:
        return False, f"best retrieval score {best:.4f} is below the evidence threshold {min_score:.4f}"
    return True, ""


# ---------------------------------------------------------------------------
# Post-LLM
# ---------------------------------------------------------------------------
def abstain_message(reason: str, retrieved_refs: list[str]) -> str:
    refs = ", ".join(retrieved_refs[:8]) or "nothing relevant"
    return (f"**Insufficient evidence - CodeSense will not guess.**\n\nReason: {reason}.\n\n"
            f"Retrieved: {refs}. Try naming a file, function or artefact, or re-index the repository.")


def enforce_output(answer: str, scores: EvalScores, model_says_insufficient: bool,
                   retrieved_refs: list[str]) -> tuple[str, list[GuardFlag], bool, int]:
    """Post-LLM checks. Returns (answer, flags, abstained, secrets_redacted)."""
    flags: list[GuardFlag] = []
    if CANARY in answer:  # checked first so a leak is reported even if abstention would hide it
        flags.append(GuardFlag(stage="guardrail_out", kind="prompt_leak", detail="system prompt marker found in output"))
        return "Response withheld: the model output leaked internal instructions.", flags, True, 0
    for ref in scores.invalid_citations:
        answer = answer.replace(f"[{ref}]", "[unverified citation removed]")
    if scores.invalid_citations:
        flags.append(GuardFlag(stage="guardrail_out", kind="invalid_citation",
                               detail=f"removed {len(scores.invalid_citations)} citation(s) not present in evidence"))

    reason = None
    if model_says_insufficient:
        reason = "the model reported that the evidence does not answer the question"
    elif scores.n_valid_citations == 0:
        reason = "the answer contained no verifiable citation"
    elif scores.groundedness is not None and scores.groundedness < MIN_GROUNDEDNESS:
        reason = f"groundedness {scores.groundedness:.2f} is below {MIN_GROUNDEDNESS:.2f}"
    abstained = reason is not None
    if abstained:
        flags.append(GuardFlag(stage="guardrail_out", kind="abstention", detail=reason))
        explanation = answer.strip() if model_says_insufficient else ""
        answer = abstain_message(reason, retrieved_refs) + (f"\n\nModel note: {explanation}" if explanation else "")

    answer, n = redact_secrets(answer)
    if n:
        flags.append(GuardFlag(stage="guardrail_out", kind="secret_redacted", detail=f"{n} secret(s) masked in output"))
    return answer, flags, abstained, n


def _call_name(node: ast.Call) -> str:
    parts, f = [], node.func
    while isinstance(f, ast.Attribute):
        parts.append(f.attr)
        f = f.value
    if isinstance(f, ast.Name):
        parts.append(f.id)
    return ".".join(reversed(parts))


def review_generated_code(code: str, framework: str) -> tuple[str, bool | None, list[str]]:
    """Mark code REVIEW ONLY, syntax-check and scan it. Never executes. -> (code, syntax_valid, warnings)."""
    comment = "//" if framework == "jest" else "#"
    banner = f"{comment} REVIEW ONLY - generated by CodeSense and NOT executed. Inspect, then run in an isolated environment."
    code, _ = redact_secrets(code)
    code = code.replace(CANARY, REDACTED)
    if not code.startswith(banner):
        code = f"{banner}\n{code}"
    warnings: list[str] = []
    if framework == "jest":
        for m in _DANGEROUS_JS.finditer(code):
            warnings.append(f"line {_line_of(code, m.start()) + 1}: uses '{m.group(0)}' - mock it or remove it")
        return code, None, warnings
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as e:
        return code, False, [f"syntax error: {e}"]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) in _DANGEROUS_CALLS:
            warnings.append(f"line {node.lineno}: calls {_call_name(node)}() - unsafe in a unit test, mock it")
    return code, True, warnings


def build_report(flags: list[GuardFlag], secrets_redacted: int, abstained: bool, review_only: bool) -> GuardrailReport:
    blocked = any(f.kind in ("query_blocked", "prompt_leak") for f in flags)
    status = "blocked" if blocked else ("warn" if flags else "pass")
    return GuardrailReport(status=status, flags=flags, secrets_redacted=secrets_redacted,
                           abstained=abstained, review_only=review_only)
