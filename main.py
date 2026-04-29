from flask import Flask, Response, jsonify, request, render_template_string
import requests
import json
import uuid
import re
import math
import html as html_lib
import threading
from collections import defaultdict
from datetime import datetime

app = Flask(__name__)

# Real-time intent detection (used by both auto_route and call_gemini)
_REALTIME_PATTERNS = re.compile(
    r"(weather|forecast|news|today|tonight|tomorrow|currently|latest|recent|stock|price|score|"
    r"天氣|氣象|新聞|今天|今日|現在|目前|最新|股價|匯率|比賽|比分|即時|查詢)",
    re.IGNORECASE,
)

# ── Storage ────────────────────────────────────────────────────────────────────
ALL_SESSIONS   = defaultdict(dict)
SESSIONS       = defaultdict(lambda: {"messages": []})
LONG_TERM_MEMORY = defaultdict(list)   # user_id → [{id, content, tags, created_at, source}]

# ── Tool Definitions ───────────────────────────────────────────────────────────
BUILTIN_TOOLS = [
    {
        "name": "get_current_datetime",
        "description": "Get the current date and time (ISO format + weekday).",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "calculate",
        "description": "Safely evaluate a mathematical expression and return the numeric result.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "Math expression, e.g. 'sqrt(16) + 2**3'"}},
            "required": ["expression"],
        },
    },
    {
        "name": "search_web",
        "description": "Search the web via DuckDuckGo Instant Answers and return a brief summary.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search query"}},
            "required": ["query"],
        },
    },
    {
        "name": "save_memory",
        "description": "Save an important fact about the user to long-term memory for future conversations.",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Fact to remember"},
                "tags": {"type": "string", "description": "Comma-separated tags, e.g. 'preference,name'"},
            },
            "required": ["content"],
        },
    },
]

def execute_tool(name, args, user_id="default"):
    try:
        if name == "get_current_datetime":
            return {"result": datetime.now().strftime("%Y-%m-%d %H:%M:%S (%A)")}

        elif name == "calculate":
            expr = args.get("expression", "")
            safe_ns = {k: getattr(math, k) for k in dir(math) if not k.startswith("_")}
            safe_ns.update({"abs": abs, "round": round, "min": min, "max": max})
            result = eval(expr, {"__builtins__": {}}, safe_ns)  # noqa: S307
            return {"result": str(result)}

        elif name == "search_web":
            query = args.get("query", "")
            resp = requests.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_redirect": "1", "no_html": "1"},
                timeout=8,
            )
            data = resp.json()
            abstract = data.get("AbstractText", "")
            related = [r.get("Text", "") for r in data.get("RelatedTopics", [])[:4] if isinstance(r, dict) and "Text" in r]
            if abstract:
                extra = ("\n\nRelated: " + " | ".join(related[:2])) if related else ""
                return {"result": abstract + extra}
            elif related:
                return {"result": "Results: " + " | ".join(related)}
            return {"result": f"No instant answer for '{query}'. Try a direct search."}

        elif name == "save_memory":
            content = (args.get("content") or "").strip()
            tags    = (args.get("tags") or "").strip()
            if content:
                LONG_TERM_MEMORY[user_id].append({
                    "id": str(uuid.uuid4()),
                    "content": content[:300],
                    "tags": tags,
                    "created_at": datetime.now().isoformat(),
                    "source": "tool",
                })
                return {"result": f"Memory saved: '{content[:80]}{'...' if len(content) > 80 else ''}'"}
            return {"result": "No content provided."}

        return {"error": f"Unknown tool: {name}"}
    except Exception as exc:
        return {"error": str(exc)}


# ── Auto Routing ───────────────────────────────────────────────────────────────
_MODEL_CATALOGUE = {
    "gemini": [("gemini-2.5-pro", "deep reasoning, multimodal, long context")],
    "nvidia": [("nvidia/llama-3.3-nemotron-super-49b-v1.5", "fast, general chat")],
}

def _keyword_fallback(msg, has_images, avail, fp, fm):
    """Simple heuristic routing: prioritize based on message type."""
    # Images → Gemini (better multimodal)
    if has_images:
        if avail["gemini"]:
            return "gemini", "gemini-2.5-pro", "📷 圖片 → Gemini (gemini-2.5-pro)"
    
    # Real-time info → Gemini (Google Search grounding)
    if _REALTIME_PATTERNS.search(msg):
        if avail["gemini"]:
            return "gemini", "gemini-2.5-pro", "🌐 即時資訊 → Gemini (gemini-2.5-pro)"
    
    # Short messages → NVIDIA (fast & cheap)
    if len(msg) < 150:
        if avail["nvidia"]:
            return "nvidia", "nvidia/llama-3.3-nemotron-super-49b-v1.5", "⚡ 快速 → NVIDIA (nemotron-super-49b)"
    
    # Default: Gemini (best reasoning)
    if avail["gemini"]:
        return "gemini", "gemini-2.5-pro", "🧠 推理 → Gemini (gemini-2.5-pro)"
    
    return fp, fm, "🎯 預設模型"

def auto_route(user_message, has_images, api_keys, fallback_provider, fallback_model):
    """Simple auto-routing based on message features (no LLM router)."""
    avail = {p: bool((api_keys or {}).get(p, "").strip()) for p in ("gemini", "nvidia")}
    
    if not avail.get("gemini") and not avail.get("nvidia"):
        return fallback_provider, fallback_model, "🎯 預設模型（無 Key）"
    
    return _keyword_fallback(user_message, has_images, avail, fallback_provider, fallback_model)


# ── Long-term Memory ───────────────────────────────────────────────────────────
def get_memory_context(user_id):
    mems = LONG_TERM_MEMORY.get(user_id, [])
    if not mems:
        return ""
    lines = ["[長期記憶 - 關於用戶的重要資訊，請在回覆時參考]"]
    for m in mems[-20:]:
        tag_str = f" [{m['tags']}]" if m.get("tags") else ""
        lines.append(f"• {m['content']}{tag_str}")
    lines.append("[記憶結束]")
    return "\n".join(lines)


def async_extract_memories(user_id, provider, api_key, model, user_message, assistant_response):
    """Background thread: ask LLM to extract memorable facts from the exchange."""
    def _run():
        try:
            prompt = (
                "Based on this conversation, identify 0-3 important personal facts or preferences the user revealed.\n\n"
                f"User: {user_message[:600]}\nAssistant: {assistant_response[:400]}\n\n"
                "If nothing memorable was revealed respond with exactly: NONE\n"
                'Otherwise respond ONLY with a JSON array like: [{"content":"fact","tags":"tag1,tag2"}]\n'
                "Extract only clear facts about the user, not hypotheticals or examples."
            )
            text = ""
            if provider == "gemini":
                r = requests.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}",
                    headers={"Content-Type": "application/json"},
                    json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"maxOutputTokens": 250, "temperature": 0}},
                    timeout=15,
                )
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
            else:
                return
            if not text or text == "NONE":
                return
            clean = re.sub(r"^```json\s*|\s*```$", "", text).strip()
            facts = json.loads(clean)
            for f in facts[:3]:
                if isinstance(f, dict) and f.get("content"):
                    LONG_TERM_MEMORY[user_id].append({
                        "id": str(uuid.uuid4()),
                        "content": f["content"][:300],
                        "tags": f.get("tags", ""),
                        "created_at": datetime.now().isoformat(),
                        "source": "auto",
                    })
        except Exception:
            pass

    threading.Thread(target=_run, daemon=True).start()


# ── Multimodal Helpers ─────────────────────────────────────────────────────────
def build_gemini_parts(text, images):
    parts = []
    if images:
        for img in images:
            parts.append({"inlineData": {"mimeType": img["media_type"], "data": img["data"]}})
    if text:
        parts.append({"text": text})
    return parts


# ── Streaming Helpers ──────────────────────────────────────────────────────────
def sse_to_openai_delta_lines(response):
    response.encoding = "utf-8"
    for raw in response.iter_lines(decode_unicode=True):
        if not raw:
            continue
        line = raw.strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            obj = json.loads(data)
        except Exception:
            continue
        choices = obj.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        text = delta.get("content")
        if text:
            yield text


def gemini_stream_text(response):
    response.encoding = "utf-8"
    for raw in response.iter_lines(decode_unicode=True):
        if not raw:
            continue
        line = raw.strip().rstrip(",")
        if not line or line in ("[", "]"):
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        try:
            obj = json.loads(line)
        except Exception:
            continue
        for cand in obj.get("candidates", []):
            for part in (cand.get("content") or {}).get("parts", []):
                text = part.get("text")
                if text:
                    yield text


# ── Streaming Thinking Filter ──────────────────────────────────────────────────
class StreamingThinkingFilter:
    def __init__(self):
        self.pairs = {
            "<think>": "</think>", "<thinking>": "</thinking>",
            "[thinking]": "[/thinking]", "<thought>": "</thought>", "[thought]": "[/thought]",
        }
        self.open_tags  = tuple(self.pairs)
        self.pending    = ""
        self.inside     = False
        self.close_tag  = ""
        self.close_buf  = ""

    def _open_suffix_len(self, text):
        best = 0
        for tag in self.open_tags:
            limit = min(len(tag) - 1, len(text))
            for s in range(limit, 0, -1):
                if text.endswith(tag[:s]):
                    best = max(best, s)
                    break
        return best

    def _close_suffix_len(self, text):
        if not self.close_tag:
            return 0
        limit = min(len(self.close_tag) - 1, len(text))
        for s in range(limit, 0, -1):
            if text.endswith(self.close_tag[:s]):
                return s
        return 0

    def _consume_normal(self, text):
        out = []
        self.pending += text
        while self.pending:
            best_idx, best_tag = -1, None
            for tag in self.open_tags:
                idx = self.pending.find(tag)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_idx, best_tag = idx, tag
            if best_tag is not None:
                if best_idx > 0:
                    out.append(self.pending[:best_idx])
                self.pending = self.pending[best_idx + len(best_tag):]
                self.inside    = True
                self.close_tag = self.pairs[best_tag]
                self.close_buf = ""
                remainder, self.pending = self.pending, ""
                if remainder:
                    out.append(self._consume_inside(remainder))
                continue
            hold = self._open_suffix_len(self.pending)
            if hold:
                safe = self.pending[:-hold]
                if safe:
                    out.append(safe)
                self.pending = self.pending[-hold:]
            else:
                out.append(self.pending)
                self.pending = ""
            break
        return "".join(out)

    def _consume_inside(self, text):
        self.close_buf += text
        idx = self.close_buf.find(self.close_tag)
        if idx != -1:
            remainder = self.close_buf[idx + len(self.close_tag):]
            self.inside    = False
            self.close_tag = ""
            self.close_buf = ""
            return self._consume_normal(remainder)
        hold = self._close_suffix_len(self.close_buf)
        self.close_buf = self.close_buf[-hold:] if hold else ""
        return ""

    def feed(self, text):
        return self._consume_inside(text) if self.inside else self._consume_normal(text)

    def flush(self):
        out, self.pending = self.pending, ""
        return "" if self.inside else out


# Gemini tools: custom functions + Google Search grounding
GEMINI_TOOLS_FORMAT = [{
    "function_declarations": [
        {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
        for t in BUILTIN_TOOLS
    ]
}]
GEMINI_GOOGLE_SEARCH_TOOL = {"google_search": {}}

def _build_gemini_contents(messages, images=None):
    contents = []
    for i, m in enumerate(messages):
        if m["role"] == "system":
            continue
        role = "user" if m["role"] == "user" else "model"
        is_last = i == len(messages) - 1
        parts = build_gemini_parts(m["content"], images if (is_last and role == "user") else None)
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})
    return contents

def _gemini_non_stream(api_key, model, payload):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    r = requests.post(url, headers={"Content-Type": "application/json"}, json=payload, timeout=120)
    if r.status_code >= 400:
        raise RuntimeError(f"Gemini error {r.status_code}: {r.text[:300]}")
    return r.json()

def _gemini_needs_realtime(messages):
    """Look at the latest user message — does it ask for real-time info?"""
    for m in reversed(messages):
        if m.get("role") == "user":
            return bool(_REALTIME_PATTERNS.search(m.get("content", "") or ""))
    return False

def _gemini_tool_loop(api_key, model, base_payload, contents, tools, user_id, max_rounds=5):
    """Run a non-streaming tool-call loop. Yields ('text'|'tool_call'|'tool_result', data)."""
    for rnd in range(max_rounds):
        payload = {**base_payload, "contents": contents, "tools": tools}
        data = _gemini_non_stream(api_key, model, payload)
        candidate = data.get("candidates", [{}])[0]
        parts = candidate.get("content", {}).get("parts", [])

        fn_calls = [p for p in parts if "functionCall" in p]
        text_parts = [p.get("text", "") for p in parts if "text" in p]

        for t in text_parts:
            if t:
                yield ("text", t)

        if not fn_calls:
            return  # done — answer streamed inline (possibly grounded by search)

        fn_responses = []
        for fc in fn_calls:
            fn_name = fc["functionCall"]["name"]
            fn_args = fc["functionCall"].get("args", {})
            yield ("tool_call", {"name": fn_name, "args": fn_args, "id": fn_name})
            res = execute_tool(fn_name, fn_args, user_id)
            result_text = res.get("result", res.get("error", "Error"))
            yield ("tool_result", {"name": fn_name, "result": result_text})
            fn_responses.append({
                "functionResponse": {"name": fn_name, "response": {"result": result_text}},
            })

        contents.append({"role": "model", "parts": parts})
        contents.append({"role": "user", "parts": fn_responses})

def call_gemini(api_key, model, system_prompt, messages, temperature, top_p, max_tokens, extra_params, images=None, tools_enabled=False, user_id="default"):
    base_payload = {
        "generationConfig": {"temperature": temperature, "topP": top_p, "maxOutputTokens": max_tokens},
    }
    if system_prompt.strip():
        base_payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}
    base_payload.update({k: v for k, v in (extra_params or {}).items() if k not in ("generationConfig", "systemInstruction")})

    contents = _build_gemini_contents(messages, images)

    if tools_enabled:
        # Gemini API rejects mixing google_search with function_declarations.
        # Pick ONE based on intent: real-time → Google Search; else → custom tools.
        prefer_search = _gemini_needs_realtime(messages)

        primary = [GEMINI_GOOGLE_SEARCH_TOOL] if prefer_search else GEMINI_TOOLS_FORMAT
        fallback = GEMINI_TOOLS_FORMAT if prefer_search else [GEMINI_GOOGLE_SEARCH_TOOL]

        try:
            yield from _gemini_tool_loop(api_key, model, base_payload, list(contents), primary, user_id)
            return
        except RuntimeError as e:
            err = str(e)
            # If primary tool errored (e.g. model doesn't support google_search), try fallback
            if "400" in err or "not supported" in err.lower() or "INVALID_ARGUMENT" in err:
                try:
                    yield from _gemini_tool_loop(api_key, model, base_payload, list(contents), fallback, user_id)
                    return
                except RuntimeError:
                    pass
            # Last resort — plain streaming
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse&key={api_key}"
            payload = {**base_payload, "contents": contents}
            resp = requests.post(url, headers={"Content-Type": "application/json"}, json=payload, stream=True, timeout=300)
            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini error {resp.status_code}: {resp.text[:300]}")
            for tok in gemini_stream_text(resp):
                yield ("text", tok)
            return

    # ── Plain streaming (no tools) ──────────────────────────────────────────
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse&key={api_key}"
    payload = {**base_payload, "contents": contents}
    resp = requests.post(url, headers={"Content-Type": "application/json"}, json=payload, stream=True, timeout=300)
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini error {resp.status_code}: {resp.text[:300]}")
    for tok in gemini_stream_text(resp):
        yield ("text", tok)


def call_openai_like(label, api_key, base_url, model, messages, temperature, top_p, max_tokens, extra_params):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": temperature,
               "top_p": top_p, "max_tokens": max_tokens, "stream": True}
    payload.update(extra_params or {})
    resp = requests.post(base_url, headers=headers, json=payload, stream=True, timeout=300)
    if resp.status_code >= 400:
        raise RuntimeError(f"{label} error {resp.status_code}: {resp.text[:300]}")
    yield from sse_to_openai_delta_lines(resp)


def provider_stream(provider, api_key, model, messages, system_prompt, temperature, top_p, max_tokens, extra_params, tools_enabled, user_id, images=None):
    """Unified provider streaming interface. Yields ('text'|'tool_call'|'tool_result'|'error', data)."""
    try:
        if provider == "gemini":
            for event in call_gemini(api_key, model, system_prompt, messages, temperature, top_p, max_tokens, extra_params, images, tools_enabled=tools_enabled, user_id=user_id):
                if isinstance(event, tuple):
                    yield event
                else:
                    yield ("text", event)
        elif provider == "nvidia":
            for tok in call_openai_like("NVIDIA NIM", api_key, "https://integrate.api.nvidia.com/v1/chat/completions", model, messages, temperature, top_p, max_tokens, extra_params):
                yield ("text", tok)
        else:
            yield ("error", f"Unsupported provider: {provider}")
    except Exception as exc:
        yield ("error", str(exc))


# ── Misc helpers ───────────────────────────────────────────────────────────────
def remove_thinking_blocks(text):
    for pat in (r"<think>.*?</think>", r"<thinking>.*?</thinking>", r"\[thinking\].*?\[/thinking\]", r"<thought>.*?</thought>"):
        text = re.sub(pat, "", text, flags=re.DOTALL)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def json_line(obj):
    return json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n"


def make_session_title(user_message, created_at=None):
    text = (user_message or "").strip()
    if text:
        single = " ".join(text.split())
        return single[:24] + ("…" if len(single) > 24 else "")
    stamp = (created_at or datetime.now().isoformat())[:16].replace("T", " ")
    return f"對話 {stamp}"


def make_message(role, content, created_at=None, message_id=None):
    return {"id": message_id or str(uuid.uuid4()), "role": role, "content": content, "created_at": created_at or datetime.now().isoformat()}


def normalize_session_messages(session_record):
    now = session_record.get("created_at", datetime.now().isoformat())
    changed, out = False, []
    for m in session_record.get("messages", []):
        item = dict(m)
        if "id" not in item:
            item["id"] = str(uuid.uuid4()); changed = True
        if "created_at" not in item:
            item["created_at"] = now;          changed = True
        out.append(item)
    if changed:
        session_record["messages"] = out
    return out


def build_memory_messages(messages):
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def build_search_snippet(text, keyword, radius=70):
    lo = (text or "").lower()
    klo = (keyword or "").lower()
    idx = lo.find(klo)
    if idx == -1:
        idx = 0
    start = max(0, idx - radius)
    end   = min(len(text), idx + len(keyword) + radius)
    snippet = html_lib.escape(text[start:end])
    if keyword:
        snippet = snippet.replace(html_lib.escape(keyword), f"<mark>{html_lib.escape(keyword)}</mark>")
    return ("…" if start > 0 else "") + snippet + ("…" if end < len(text) else "")


def ensure_session_record(user_id, session_id, initial_message=""):
    sessions = ALL_SESSIONS[user_id]
    if session_id not in sessions:
        now = datetime.now().isoformat()
        sessions[session_id] = {"messages": [], "is_favorite": False, "created_at": now, "updated_at": now, "title": make_session_title(initial_message, now)}
    else:
        rec = sessions[session_id]
        rec.setdefault("messages",     [])
        rec.setdefault("is_favorite",  False)
        rec.setdefault("created_at",   datetime.now().isoformat())
        rec.setdefault("updated_at",   rec["created_at"])
        rec.setdefault("title",        make_session_title(initial_message, rec["created_at"]))
    return sessions[session_id]


def trim_memory(messages, memory_turns):
    non_sys = [m for m in messages if m.get("role") != "system"]
    keep    = max(0, int(memory_turns)) * 2
    return non_sys[-keep:] if keep else []


def get_provider_key(api_keys, provider):
    return (api_keys or {}).get(provider, "").strip()


# ── HTML ───────────────────────────────────────────────────────────────────────
HTML = r'''
<!doctype html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>My ChatGPT Studio</title>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg: #0b1020; --bg-soft: #121933;
      --bg-body-start: #0b1020; --bg-body-mid: #0e152b; --bg-body-end: #0a1020;
      --bg-glow-1: rgba(110,168,254,0.18); --bg-glow-2: rgba(139,92,246,0.16);
      --panel: rgba(16,24,48,0.84); --panel-strong: rgba(18,26,52,0.96);
      --panel-light: rgba(255,255,255,0.05);
      --text: #e7ecff; --muted: #9aa8d6; --text-strong: #f3f6ff; --text-soft: #dbe7ff;
      --border: rgba(255,255,255,0.08);
      --accent: #6ea8fe; --accent-2: #8b5cf6; --accent-3: #22c55e;
      --danger: #f87171; --warn: #fbbf24;
      --shadow: 0 20px 60px rgba(0,0,0,0.30);
      --surface-1: rgba(255,255,255,0.04); --surface-2: rgba(255,255,255,0.06);
      --surface-3: rgba(7,12,28,0.58); --surface-4: rgba(7,12,28,0.82);
      --workspace-bg: linear-gradient(180deg,rgba(255,255,255,0.02),rgba(255,255,255,0.01)),
        radial-gradient(circle at 10% 20%,rgba(110,168,254,0.08),transparent 18%),
        radial-gradient(circle at 90% 0%,rgba(139,92,246,0.08),transparent 18%);
      --sidebar-bg: radial-gradient(circle at top left,rgba(110,168,254,0.16),transparent 32%),
        linear-gradient(180deg,rgba(15,22,44,0.96),rgba(11,16,32,0.96));
      --chip-bg: rgba(255,255,255,0.05); --btn-secondary-bg: rgba(255,255,255,0.07);
      --input-placeholder: #6e7ba9;
      --message-user: linear-gradient(135deg,rgba(59,130,246,0.32),rgba(14,165,233,0.18));
      --message-assistant: rgba(255,255,255,0.05);
      --message-tool: linear-gradient(135deg,rgba(251,191,36,0.18),rgba(239,68,68,0.12));
      --code-bg: rgba(0,0,0,0.3); --pre-bg: rgba(0,0,0,0.4);
      --radius-xl: 24px; --radius-lg: 18px; --radius-md: 14px; --radius-sm: 12px;
    }
    body[data-theme="light"] {
      --bg: #eef3fb; --bg-soft: #dfe8f5;
      --bg-body-start: #f7fbff; --bg-body-mid: #edf4fb; --bg-body-end: #e8eef8;
      --bg-glow-1: rgba(59,130,246,0.12); --bg-glow-2: rgba(14,165,233,0.10);
      --panel: rgba(255,255,255,0.82); --panel-strong: rgba(255,255,255,0.96);
      --panel-light: rgba(31,41,55,0.05);
      --text: #182235; --muted: #5f6f90; --text-strong: #0f172a; --text-soft: #24324b;
      --border: rgba(31,41,55,0.10); --shadow: 0 18px 48px rgba(28,51,84,0.12);
      --surface-1: rgba(15,23,42,0.04); --surface-2: rgba(15,23,42,0.06);
      --surface-3: rgba(255,255,255,0.88); --surface-4: rgba(255,255,255,0.98);
      --workspace-bg: linear-gradient(180deg,rgba(255,255,255,0.55),rgba(255,255,255,0.22)),
        radial-gradient(circle at 10% 20%,rgba(59,130,246,0.08),transparent 20%),
        radial-gradient(circle at 90% 0%,rgba(14,165,233,0.08),transparent 18%);
      --sidebar-bg: radial-gradient(circle at top left,rgba(59,130,246,0.10),transparent 32%),
        linear-gradient(180deg,rgba(255,255,255,0.96),rgba(244,248,253,0.96));
      --chip-bg: rgba(15,23,42,0.04); --btn-secondary-bg: rgba(15,23,42,0.05);
      --input-placeholder: #8190ac;
      --message-user: linear-gradient(135deg,rgba(59,130,246,0.18),rgba(14,165,233,0.12));
      --message-assistant: rgba(255,255,255,0.72);
      --message-tool: linear-gradient(135deg,rgba(251,191,36,0.12),rgba(239,68,68,0.08));
      --code-bg: rgba(15,23,42,0.08); --pre-bg: rgba(15,23,42,0.06);
    }
    *{box-sizing:border-box;} html,body{height:100%;}
    body{margin:0;font-family:Inter,"Noto Sans TC","Microsoft JhengHei",Arial,sans-serif;
      color:var(--text);
      background:radial-gradient(circle at top left,var(--bg-glow-1),transparent 24%),
        radial-gradient(circle at top right,var(--bg-glow-2),transparent 22%),
        linear-gradient(180deg,var(--bg-body-start) 0%,var(--bg-body-mid) 50%,var(--bg-body-end) 100%);
      overflow:hidden;transition:background .25s,color .25s;}

    .app-shell{display:grid;grid-template-columns:220px 360px 1fr;height:100vh;gap:18px;padding:18px;}
    .glass{background:var(--panel);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);border:1px solid var(--border);box-shadow:var(--shadow);}
    .sidebar{border-radius:28px;overflow:hidden;display:flex;flex-direction:column;min-height:0;}
    .brand{padding:22px 22px 16px;border-bottom:1px solid var(--border);background:linear-gradient(180deg,var(--surface-2),rgba(255,255,255,0.01));}
    .brand-top{display:flex;align-items:center;gap:14px;margin-bottom:10px;}
    .logo{width:48px;height:48px;border-radius:16px;display:grid;place-items:center;background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;font-weight:800;font-size:18px;box-shadow:0 12px 30px rgba(110,168,254,0.35);}
    .brand h1{margin:0;font-size:22px;letter-spacing:.2px;}
    .brand p{margin:2px 0 0;color:var(--muted);font-size:13px;line-height:1.5;}
    .session-card{margin-top:14px;padding:12px 14px;border-radius:16px;background:var(--surface-1);border:1px solid var(--border);}
    .session-label{font-size:11px;text-transform:uppercase;letter-spacing:.12em;color:var(--muted);margin-bottom:6px;}
    .session-value{font-family:monospace;font-size:12px;color:var(--text-soft);word-break:break-all;}
    .sessions-sidebar{border-radius:28px;overflow:hidden;display:flex;flex-direction:column;min-height:0;position:relative;background:var(--sidebar-bg);backdrop-filter:blur(18px);-webkit-backdrop-filter:blur(18px);border:1px solid var(--border);box-shadow:var(--shadow);}
    .sessions-sidebar-header{padding:22px 20px 14px;border-bottom:1px solid var(--border);background:linear-gradient(180deg,rgba(255,255,255,.06),rgba(255,255,255,.015));display:flex;align-items:flex-start;justify-content:space-between;gap:12px;}
    .sessions-sidebar-kicker{font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:.18em;color:color-mix(in srgb,var(--accent) 56%,var(--text) 44%);margin-bottom:8px;}
    .sessions-sidebar-title{margin:0;font-size:20px;font-weight:800;line-height:1.1;color:var(--text-strong);}
    .sessions-sidebar-subtitle{margin:8px 0 0;color:var(--muted);font-size:12px;line-height:1.5;}
    .sessions-count-badge{flex-shrink:0;min-width:42px;padding:8px 10px;border-radius:999px;text-align:center;background:var(--chip-bg);border:1px solid var(--border);color:var(--text-soft);font-size:12px;font-weight:700;box-shadow:inset 0 1px 0 rgba(255,255,255,.05);}
    .sessions-toolbar{padding:14px 14px 0;display:flex;align-items:center;gap:10px;flex-direction:column;}
    .sidebar-tool-block{width:100%;padding:12px;border-radius:16px;background:var(--surface-1);border:1px solid var(--border);}
    .sidebar-tool-head{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;}
    .sidebar-tool-title{margin:0;font-size:12px;font-weight:800;color:var(--text-soft);letter-spacing:.08em;text-transform:uppercase;}
    .sidebar-tool-count{font-size:11px;color:var(--muted);}
    .sidebar-search-input{padding-right:42px;}
    .sidebar-search-wrap{position:relative;}
    .sidebar-search-clear{position:absolute;top:50%;right:8px;transform:translateY(-50%);width:28px;height:28px;padding:0;border-radius:999px;background:var(--chip-bg);color:var(--muted);font-size:14px;}
    .sidebar-search-results,.favorites-list,.memories-list{margin-top:10px;display:flex;flex-direction:column;gap:8px;max-height:180px;overflow-y:auto;}
    .search-result-item,.favorite-item{padding:10px 12px;border-radius:14px;background:var(--surface-1);border:1px solid var(--border);cursor:pointer;transition:.18s ease;}
    .search-result-item:hover,.favorite-item:hover{transform:translateY(-1px);border-color:rgba(110,168,254,.28);background:color-mix(in srgb,var(--surface-1) 78%,var(--accent) 22%);}
    .search-result-top,.favorite-item-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;}
    .search-result-session,.favorite-item-session{font-size:12px;font-weight:700;color:var(--text-soft);}
    .search-result-time,.favorite-item-time{font-size:11px;color:var(--muted);flex-shrink:0;}
    .search-result-snippet,.favorite-item-snippet{margin:0;color:var(--muted);font-size:12px;line-height:1.55;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:3;overflow:hidden;word-break:break-word;}
    .search-result-snippet mark{background:rgba(251,191,36,.28);color:inherit;padding:0 2px;border-radius:4px;}
    .sidebar-empty-mini{padding:10px 12px;border-radius:12px;background:var(--surface-1);border:1px dashed var(--border);color:var(--muted);font-size:12px;line-height:1.5;}
    .sessions-sidebar-content{flex:1;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:10px;}
    .sessions-new-btn{width:100%;padding:13px 14px;border-radius:16px;background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;border:none;font-size:13px;font-weight:700;cursor:pointer;transition:all .2s ease;flex-shrink:0;box-shadow:0 12px 30px rgba(110,168,254,.24);letter-spacing:.02em;}
    .sessions-new-btn:hover{transform:translateY(-2px) scale(1.01);box-shadow:0 16px 36px rgba(110,168,254,.30);}
    .session-item-compact{position:relative;padding:14px 14px 14px 16px;border-radius:18px;background:linear-gradient(180deg,var(--surface-2),var(--surface-1)),rgba(8,12,25,.28);border:1px solid var(--border);cursor:pointer;color:var(--text-soft);transition:all .2s ease;display:flex;flex-direction:column;align-items:stretch;gap:10px;overflow:hidden;box-shadow:inset 0 1px 0 var(--surface-2);}
    .session-item-compact:hover{transform:translateY(-2px);background:linear-gradient(180deg,rgba(110,168,254,.12),rgba(255,255,255,.04)),rgba(12,18,36,.72);border-color:rgba(110,168,254,.26);box-shadow:0 12px 28px rgba(0,0,0,.18);}
    .session-item-compact.active{background:linear-gradient(135deg,rgba(110,168,254,.26),rgba(139,92,246,.14)),rgba(10,16,32,.8);border-color:rgba(110,168,254,.42);color:#fff;box-shadow:0 14px 32px rgba(17,28,58,.28);}
    .session-item-compact.active::before{content:"";position:absolute;top:14px;bottom:14px;left:0;width:4px;border-radius:0 999px 999px 0;background:linear-gradient(180deg,#86b7ff,#8b5cf6);}
    .session-item-compact-main{min-width:0;display:flex;align-items:flex-start;justify-content:space-between;gap:10px;}
    .session-item-compact-title{flex:1 1 auto;margin:0;font-size:13px;font-weight:700;line-height:1.45;color:inherit;display:-webkit-box;-webkit-box-orient:vertical;-webkit-line-clamp:2;overflow:hidden;word-break:break-word;}
    .session-item-compact-meta{display:flex;align-items:center;justify-content:space-between;gap:10px;color:var(--muted);font-size:11px;line-height:1;}
    .session-item-compact-stat{display:inline-flex;align-items:center;gap:6px;padding:6px 8px;border-radius:999px;background:var(--chip-bg);color:inherit;border:1px solid var(--border);}
    .session-item-compact-time{flex-shrink:0;color:inherit;}
    .session-item-compact-delete{width:28px;height:28px;border-radius:999px;background:rgba(248,113,113,.10);border:1px solid rgba(248,113,113,.18);color:#f87171;cursor:pointer;font-size:16px;padding:0;flex-shrink:0;line-height:1;transition:all .2s ease;}
    .session-item-compact-delete:hover{background:rgba(248,113,113,.18);border-color:rgba(248,113,113,.28);transform:scale(1.06);}
    .sessions-empty{padding:18px 16px;border-radius:18px;background:var(--surface-1);border:1px dashed var(--border);color:var(--muted);}
    .sessions-empty-title{margin:0 0 6px;color:var(--text-strong);font-size:13px;font-weight:700;}
    .sessions-empty-copy{margin:0;font-size:12px;line-height:1.6;}
    .settings{padding:20px;overflow:auto;min-height:0;}
    .section{margin-bottom:18px;padding:16px;border-radius:18px;background:var(--surface-1);border:1px solid var(--border);}
    .section-title{display:flex;align-items:center;justify-content:space-between;margin-bottom:12px;font-size:14px;font-weight:700;}
    .hint{color:var(--muted);font-size:12px;line-height:1.5;}
    .param-controls{display:grid;gap:12px;margin-top:14px;}
    .param-control{padding:14px;border-radius:16px;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.06);}
    .param-control-head{display:flex;align-items:baseline;justify-content:space-between;gap:10px;margin-bottom:10px;}
    .param-control-title{margin:0;font-size:13px;font-weight:700;color:var(--text-soft);}
    .param-control-value{min-width:52px;text-align:right;font-size:12px;font-weight:700;color:color-mix(in srgb,var(--accent) 72%,var(--text) 28%);}
    .param-control-row{display:grid;grid-template-columns:1fr 92px;gap:12px;align-items:center;}
    .param-range{padding:0;height:6px;border:none;border-radius:999px;appearance:none;background:linear-gradient(90deg,rgba(110,168,254,.9),rgba(139,92,246,.9));box-shadow:inset 0 0 0 1px rgba(255,255,255,.08);}
    .param-range::-webkit-slider-thumb{appearance:none;width:18px;height:18px;border-radius:50%;border:2px solid color-mix(in srgb,var(--panel-strong) 65%,white 35%);background:color-mix(in srgb,var(--panel-strong) 88%,black 12%);box-shadow:0 4px 12px rgba(0,0,0,.25);cursor:pointer;}
    .param-range::-moz-range-thumb{width:18px;height:18px;border-radius:50%;border:2px solid color-mix(in srgb,var(--panel-strong) 65%,white 35%);background:color-mix(in srgb,var(--panel-strong) 88%,black 12%);box-shadow:0 4px 12px rgba(0,0,0,.25);cursor:pointer;}
    .param-range::-moz-range-track{height:6px;border:none;border-radius:999px;background:linear-gradient(90deg,rgba(110,168,254,.9),rgba(139,92,246,.9));}
    .param-number{text-align:right;font-variant-numeric:tabular-nums;}
    .param-hint{margin:8px 0 0;color:var(--muted);font-size:11px;line-height:1.5;}
    label{display:block;margin:12px 0 6px;font-size:12px;color:var(--text-soft);font-weight:600;}
    input,select,textarea,button{width:100%;border:1px solid var(--border);border-radius:14px;font-size:14px;outline:none;transition:.18s ease;font-family:inherit;}
    input,select,textarea{padding:12px 14px;color:var(--text);background:var(--surface-3);}
    input::placeholder,textarea::placeholder{color:var(--input-placeholder);}
    input:focus,select:focus,textarea:focus{border-color:rgba(110,168,254,.65);box-shadow:0 0 0 4px rgba(110,168,254,.13);background:var(--surface-4);}
    textarea{resize:vertical;min-height:88px;line-height:1.55;}
    button{border:none;padding:12px 14px;cursor:pointer;font-weight:700;}
    button:hover{transform:translateY(-1px);}
    button:active{transform:translateY(0);}
    .btn-primary{color:#fff;background:linear-gradient(135deg,var(--accent),var(--accent-2));box-shadow:0 14px 28px rgba(91,131,255,.28);}
    .btn-secondary{color:var(--text);background:var(--btn-secondary-bg);border:1px solid var(--border);}
    .btn-danger{color:#fff;background:linear-gradient(135deg,#ef4444,#f97316);}
    .btn-sm{padding:6px 12px;font-size:12px;width:auto;border-radius:10px;}
    .grid-2,.grid-3{display:grid;gap:10px;}
    .grid-2{grid-template-columns:1fr 1fr;}
    .grid-3{grid-template-columns:repeat(3,1fr);}

    /* Toggle switch */
    .sw{position:relative;display:inline-block;width:44px;height:24px;flex-shrink:0;}
    .sw input{opacity:0;width:0;height:0;}
    .sw-track{position:absolute;cursor:pointer;inset:0;background:rgba(255,255,255,.1);border-radius:999px;transition:.2s;border:1px solid var(--border);}
    .sw-track::before{content:'';position:absolute;height:18px;width:18px;left:2px;bottom:2px;background:white;border-radius:50%;transition:.2s;}
    .sw input:checked+.sw-track{background:linear-gradient(135deg,var(--accent),var(--accent-2));}
    .sw input:checked+.sw-track::before{transform:translateX(20px);}

    /* Tool chips */
    .tools-chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px;}
    .tool-chip{display:inline-flex;align-items:center;gap:5px;padding:5px 10px;border-radius:999px;background:rgba(110,168,254,.10);border:1px solid rgba(110,168,254,.22);color:var(--accent);font-size:11px;font-weight:600;}

    /* Memory items */
    .memory-item{padding:9px 11px;border-radius:12px;background:var(--surface-1);border:1px solid var(--border);font-size:12px;color:var(--text-soft);}
    .memory-item-text{margin:0 0 4px;line-height:1.5;}
    .memory-item-foot{display:flex;justify-content:space-between;align-items:center;}
    .memory-item-meta{font-size:10px;color:var(--muted);}
    .memory-add-row{display:flex;gap:6px;margin-top:8px;align-items:center;}
    .memory-add-row input{flex:1;padding:8px 10px;font-size:12px;}
    .memory-add-row button{width:auto;padding:8px 12px;font-size:12px;border-radius:10px;}

    /* Route badge */
    .route-badge{padding:8px 14px;border-radius:12px;background:linear-gradient(135deg,rgba(110,168,254,.18),rgba(139,92,246,.12));border:1px solid rgba(110,168,254,.32);color:color-mix(in srgb,var(--accent) 80%,var(--text) 20%);font-size:12px;font-weight:700;display:none;max-width:320px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;box-shadow:0 4px 12px rgba(110,168,254,.15);animation:fadeInSlide .35s ease-out;}\n    .route-badge.visible{display:inline-block;}\n    @keyframes fadeInSlide{from{opacity:0;transform:translateY(-4px);}to{opacity:1;transform:translateY(0);}}

    /* Image previews */
    .image-preview-area{display:flex;flex-wrap:wrap;gap:8px;padding:6px 8px 0;}
    .img-thumb{position:relative;width:70px;height:70px;border-radius:10px;overflow:hidden;border:1px solid var(--border);}
    .img-thumb img{width:100%;height:100%;object-fit:cover;}
    .img-thumb-del{position:absolute;top:2px;right:2px;width:20px;height:20px;border-radius:50%;background:rgba(0,0,0,.6);color:white;border:none;padding:0;font-size:13px;line-height:1;cursor:pointer;display:flex;align-items:center;justify-content:center;}
    .img-thumb-del:hover{transform:scale(1.1);}
    .img-upload-btn{display:inline-flex;align-items:center;justify-content:center;width:32px;height:32px;border-radius:10px;background:var(--chip-bg);border:1px solid var(--border);cursor:pointer;color:var(--muted);font-size:18px;flex-shrink:0;transition:.18s;}
    .img-upload-btn:hover{background:var(--surface-2);color:var(--accent);}

    /* Workspace */
    .workspace{display:flex;flex-direction:column;min-width:0;min-height:0;border-radius:28px;overflow:hidden;}
    .workspace-top{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:18px 22px;border-bottom:1px solid var(--border);background:linear-gradient(180deg,var(--surface-1),rgba(255,255,255,.01));}
    .workspace-title h2{margin:0;font-size:20px;}
    .workspace-title p{margin:5px 0 0;color:var(--muted);font-size:13px;}
    .status-chip{display:inline-flex;align-items:center;gap:8px;padding:10px 14px;border-radius:999px;background:var(--chip-bg);border:1px solid var(--border);color:var(--text-soft);font-size:12px;max-width:46%;}
    .status-dot{width:9px;height:9px;border-radius:50%;background:var(--accent-3);box-shadow:0 0 0 6px rgba(34,197,94,.14);flex:0 0 auto;}
    .status-dot.error{background:var(--danger);box-shadow:0 0 0 6px rgba(248,113,113,.14);}
    .status-dot.warn{background:var(--warn);box-shadow:0 0 0 6px rgba(251,191,36,.14);}
    .workspace-top-right{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:flex-end;}

    /* Chat */
    .chat-area{flex:1;overflow:auto;padding:24px;position:relative;background:var(--workspace-bg);}
    .chat-stack{max-width:1020px;margin:0 auto;display:flex;flex-direction:column;gap:16px;}
    .welcome{padding:22px;border-radius:24px;background:var(--surface-1);border:1px solid var(--border);}
    .welcome h3{margin:0 0 10px;font-size:22px;}
    .welcome p{margin:0;color:var(--muted);line-height:1.7;}
    .msg{display:flex;gap:12px;align-items:flex-start;}
    .avatar{width:38px;height:38px;border-radius:14px;display:grid;place-items:center;font-weight:800;flex:0 0 auto;margin-top:4px;color:white;}
    .avatar.user{background:linear-gradient(135deg,#38bdf8,#2563eb);}
    .avatar.assistant{background:linear-gradient(135deg,#8b5cf6,#d946ef);}
    .avatar.system{background:linear-gradient(135deg,#f59e0b,#ef4444);}
    .avatar.tool{background:linear-gradient(135deg,#f59e0b,#ef4444);font-size:18px;}
    .bubble{max-width:min(85%,860px);padding:16px 18px;border-radius:22px;white-space:pre-wrap;line-height:1.75;word-break:break-word;position:relative;border:1px solid rgba(255,255,255,.06);box-shadow:0 14px 30px rgba(0,0,0,.14);overflow-x:auto;}
    .bubble code{background:var(--code-bg);padding:2px 6px;border-radius:4px;font-family:monospace;font-size:.9em;}
    .bubble pre{background:var(--pre-bg);padding:12px;border-radius:8px;overflow-x:auto;margin:8px 0;}
    .bubble pre code{background:none;padding:0;border-radius:0;}
    .bubble strong{color:#fbbf24;} .bubble em{color:#8b5cf6;}
    .bubble ul,.bubble ol{margin:8px 0 8px 20px;} .bubble li{margin:4px 0;}
    .bubble blockquote{border-left:3px solid #6ea8fe;padding-left:12px;margin:8px 0;opacity:.9;}
    .bubble a{color:#6ea8fe;text-decoration:underline;} .bubble a:hover{color:#8b5cf6;}
    .msg.user{justify-content:flex-end;}
    .msg.user .avatar{order:2;}
    .msg.user .bubble{order:1;background:var(--message-user);border-bottom-right-radius:8px;}
    .msg.assistant .bubble{background:var(--message-assistant);border-bottom-left-radius:8px;}
    /* Tool call bubble */
    .msg.tool .bubble{background:var(--message-tool);border-bottom-left-radius:8px;font-family:monospace;font-size:13px;}
    .tool-call-name{font-weight:800;color:var(--warn);margin-bottom:6px;}
    .tool-call-args{background:var(--code-bg);padding:8px;border-radius:8px;margin:4px 0;white-space:pre-wrap;font-size:11px;color:var(--muted);}
    .tool-call-result{margin-top:6px;color:var(--accent-3);font-weight:600;}
    .tool-call-result.pending{color:var(--muted);animation:pulse 1.2s infinite;}
    @keyframes pulse{0%,100%{opacity:1;}50%{opacity:.4;}}
    .favorite-toggle{width:auto;padding:6px 10px;border-radius:999px;background:var(--chip-bg);border:1px solid var(--border);color:var(--muted);font-size:12px;font-weight:700;}
    .favorite-toggle.active{background:rgba(251,191,36,.16);border-color:rgba(251,191,36,.28);color:#f59e0b;}

    /* Composer */
    .composer{padding:18px 22px 22px;border-top:1px solid var(--border);background:color-mix(in srgb,var(--surface-3) 84%,transparent 16%);}
    .composer-shell{max-width:1020px;margin:0 auto;display:grid;grid-template-columns:1fr 190px;gap:14px;}
    .composer-box{padding:12px;border-radius:24px;background:var(--surface-1);border:1px solid var(--border);}
    .composer-inner{display:flex;align-items:flex-end;gap:8px;padding:0 8px 2px;}
    .composer textarea{min-height:90px;border:none;background:transparent;box-shadow:none;padding:8px 8px 2px;resize:none;flex:1;}
    .composer textarea:focus{border:none;box-shadow:none;background:transparent;}
    .composer-meta{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:8px 8px 4px;color:var(--muted);font-size:12px;}
    .composer-actions{display:flex;flex-direction:column;gap:12px;}
    .tiny{font-size:12px;color:var(--muted);line-height:1.6;}
    .provider-badge{padding:5px 10px;border-radius:999px;background:color-mix(in srgb,var(--accent) 14%,transparent 86%);color:color-mix(in srgb,var(--accent) 55%,var(--text) 45%);font-size:12px;border:1px solid color-mix(in srgb,var(--accent) 20%,var(--border) 80%);}
    .theme-toggle{display:inline-flex;align-items:center;gap:8px;width:auto;padding:6px;border-radius:999px;background:var(--chip-bg);border:1px solid var(--border);}
    .theme-toggle-label{font-size:11px;font-weight:700;color:var(--muted);letter-spacing:.08em;text-transform:uppercase;}
    .theme-toggle-button{width:auto;min-width:80px;padding:8px 12px;border-radius:999px;background:linear-gradient(135deg,var(--accent),var(--accent-2));color:#fff;font-size:12px;box-shadow:0 10px 24px rgba(91,131,255,.22);}
    .footer-note{margin-top:12px;color:var(--muted);font-size:12px;line-height:1.6;}

    @media(max-width:1180px){.app-shell{grid-template-columns:200px 300px 1fr;}.grid-3{grid-template-columns:1fr;}}
    @media(max-width:920px){body{overflow:auto;}.app-shell{grid-template-columns:1fr;height:auto;min-height:100vh;}.sidebar,.workspace,.sessions-sidebar{min-height:unset;}.workspace-top{flex-direction:column;align-items:flex-start;}.status-chip{max-width:100%;width:100%;}.composer-shell{grid-template-columns:1fr;}.composer-actions{flex-direction:row;}.composer-actions button{flex:1;}.bubble{max-width:100%;}}
    @media(max-width:640px){.app-shell{padding:10px;gap:10px;}.brand,.settings,.workspace-top,.chat-area,.composer{padding-left:14px;padding-right:14px;}.grid-2,.grid-3{grid-template-columns:1fr;}.logo{width:42px;height:42px;border-radius:14px;}.welcome h3{font-size:19px;}.chat-stack{gap:12px;}.msg{gap:10px;}.avatar{width:34px;height:34px;border-radius:12px;}}
  </style>
</head>
<body>
<div class="app-shell">

  <!-- ── Col 1: Session list ──────────────────────── -->
  <aside class="sessions-sidebar glass">
    <div class="sessions-sidebar-header">
      <div>
        <div class="sessions-sidebar-kicker">Workspace</div>
        <h2 class="sessions-sidebar-title">對話歷史</h2>
        <p class="sessions-sidebar-subtitle">切換最近會話，從同一個工作區繼續聊。</p>
      </div>
      <div class="sessions-count-badge" id="sessionCount">0</div>
    </div>
    <div class="sessions-toolbar">
      <button type="button" class="sessions-new-btn" onclick="newSession()">+ 開新對話</button>

      <!-- Search -->
      <div class="sidebar-tool-block">
        <div class="sidebar-tool-head">
          <p class="sidebar-tool-title">搜尋對話</p>
          <span class="sidebar-tool-count" id="searchResultCount">0</span>
        </div>
        <div class="sidebar-search-wrap">
          <input id="historySearchInput" class="sidebar-search-input" type="text" placeholder="搜尋過去聊天關鍵字" oninput="handleSearchInput(event)">
          <button type="button" class="sidebar-search-clear" onclick="clearSearch()">×</button>
        </div>
        <div class="sidebar-search-results" id="searchResults"></div>
      </div>

      <!-- Favorites -->
      <div class="sidebar-tool-block">
        <div class="sidebar-tool-head">
          <p class="sidebar-tool-title">收藏對話</p>
          <span class="sidebar-tool-count" id="favoritesCount">0</span>
        </div>
        <div class="favorites-list" id="favoritesList"></div>
      </div>

      <!-- Long-term Memory -->
      <div class="sidebar-tool-block">
        <div class="sidebar-tool-head">
          <p class="sidebar-tool-title">🧠 長期記憶</p>
          <span class="sidebar-tool-count" id="memoriesCount">0</span>
        </div>
        <div class="memories-list" id="memoriesList">
          <div class="sidebar-empty-mini">暫無記憶。對話後會自動提取，或手動新增。</div>
        </div>
        <div class="memory-add-row">
          <input id="manualMemoryInput" type="text" placeholder="手動新增記憶…">
          <button type="button" class="btn-primary" onclick="addManualMemory()">+</button>
        </div>
      </div>
    </div>
    <div class="sessions-sidebar-content" id="sessionsListCompact"></div>
  </aside>

  <!-- ── Col 2: Settings ─────────────────────────── -->
  <aside class="sidebar glass">
    <div class="brand">
      <div class="brand-top">
        <div class="logo">AI</div>
        <div>
          <h1>My ChatGPT Studio</h1>
          <p>多模型 · 多模態 · 工具調用 · 長期記憶</p>
        </div>
      </div>
      <div class="theme-toggle">
        <span class="theme-toggle-label">Theme</span>
        <button type="button" class="theme-toggle-button" id="themeToggle" onclick="toggleTheme()">Dark</button>
      </div>
      <div class="session-card">
        <div class="session-label">Session ID</div>
        <div class="session-value" id="session_id"></div>
      </div>
    </div>

    <div class="settings">

      <!-- Model -->
      <div class="section">
        <div class="section-title">
          <span>模型設定</span>
          <span class="provider-badge" id="providerBadge">Gemini</span>
        </div>
        <div class="hint">支援 Gemini、NVIDIA NIM。</div>
        <label>Provider</label>
        <select id="provider" onchange="loadModelPreset()">
          <option value="gemini">Gemini (Google)</option>
          <option value="nvidia">NVIDIA NIM</option>
        </select>
        <label>Model Preset</label>
        <select id="modelPreset" onchange="applyPreset()"></select>
        <label>自訂 Model 名稱</label>
        <input id="model" value="gemini-2.5-flash" placeholder="例如 gemini-2.5-flash">
      </div>

      <!-- Auto Routing -->
      <div class="section">
        <div class="section-title">
          <span>🧭 Auto Routing</span>
          <label class="sw"><input type="checkbox" id="autoRouting"><span class="sw-track"></span></label>
        </div>
        <div class="hint">自動根據問題類型（程式/數學/創作/快速問答）與是否有圖片，選擇最合適的模型。需有對應 API Key。</div>
      </div>

      <!-- Tool Use -->
      <div class="section">
        <div class="section-title">
          <span>🔧 Tool Use / MCP</span>
          <label class="sw"><input type="checkbox" id="toolsEnabled"><span class="sw-track"></span></label>
        </div>
        <div class="hint">啟用後 AI 可調用內建工具（Gemini 支援完整函數呼叫）。</div>
        <div class="tools-chips">
          <span class="tool-chip">🕐 get_current_datetime</span>
          <span class="tool-chip">🔢 calculate</span>
          <span class="tool-chip">🌐 search_web (DuckDuckGo)</span>
          <span class="tool-chip">🧠 save_memory</span>
        </div>
      </div>

      <!-- API Keys -->
      <div class="section">
        <div class="section-title"><span>API Keys</span></div>
        <div class="hint">API Key 僅保留在頁面，不寫入瀏覽器儲存。</div>
        <label>Gemini API Key</label><input id="gemini_key" type="password" placeholder="AIza...">
        <label>NVIDIA NIM API Key</label><input id="nvidia_key" type="password" placeholder="nvapi-...">
      </div>

      <!-- System Prompt & Params -->
      <div class="section">
        <div class="section-title"><span>Prompt 與參數</span></div>
        <label>System Prompt</label>
        <textarea id="systemPrompt">你是一個有幫助、簡潔、誠實的 AI 助手。請務必使用繁體中文（Traditional Chinese）回覆所有訊息。</textarea>
        <div class="param-controls">
          <div class="param-control">
            <div class="param-control-head"><p class="param-control-title">temperature</p><span class="param-control-value" id="temperature_display">0.7</span></div>
            <div class="param-control-row">
              <input class="param-range" id="temperature_range" type="range" min="0" max="2" step="0.1" value="0.7">
              <input class="param-number" id="temperature" type="number" min="0" max="2" step="0.1" value="0.7">
            </div>
          </div>
          <div class="param-control">
            <div class="param-control-head"><p class="param-control-title">top_p</p><span class="param-control-value" id="top_p_display">1.0</span></div>
            <div class="param-control-row">
              <input class="param-range" id="top_p_range" type="range" min="0" max="1" step="0.05" value="1.0">
              <input class="param-number" id="top_p" type="number" min="0" max="1" step="0.05" value="1.0">
            </div>
          </div>
          <div class="param-control">
            <div class="param-control-head"><p class="param-control-title">max_tokens</p><span class="param-control-value" id="max_tokens_display">1024</span></div>
            <div class="param-control-row">
              <input class="param-range" id="max_tokens_range" type="range" min="128" max="8192" step="64" value="1024">
              <input class="param-number" id="max_tokens" type="number" min="128" max="8192" step="64" value="1024">
            </div>
          </div>
        </div>
        <label>短期記憶保留回合數</label>
        <input id="memory_turns" type="number" step="1" value="6">
        <label>額外 JSON 參數（可留空）</label>
        <textarea id="extra_json" placeholder='{"presence_penalty":0.3}'></textarea>
      </div>

      <!-- Controls -->
      <div class="section">
        <div class="section-title"><span>對話控制</span></div>
        <div class="grid-2">
          <button type="button" class="btn-secondary" onclick="regenerateResponse()">重新生成</button>
          <button type="button" class="btn-secondary" onclick="clearMemory()">清空記憶</button>
        </div>
        <div class="grid-2" style="margin-top:8px;">
          <button type="button" class="btn-secondary" onclick="exportChat('txt')">匯出 TXT</button>
          <button type="button" class="btn-secondary" onclick="exportChat('md')">匯出 MD</button>
        </div>
        <div style="margin-top:8px;">
          <button type="button" class="btn-secondary" style="width:100%;" onclick="exportChat('json')">匯出 JSON</button>
        </div>
        <div style="margin-top:8px;">
          <button type="button" class="btn-secondary" style="width:100%;background:rgba(248,113,113,.08);border-color:rgba(248,113,113,.2);color:#f87171;" onclick="clearAllMemories()">清除所有長期記憶</button>
        </div>
        <div class="footer-note">整個 project 仍為單一 Python 檔案。</div>
      </div>
    </div>
  </aside>

  <!-- ── Col 3: Chat workspace ───────────────────── -->
  <main class="workspace glass">
    <div class="workspace-top">
      <div class="workspace-title">
        <h2>多模型聊天工作台</h2>
        <p>Streaming · 短期記憶 · 長期記憶 · 多模態 · Auto Routing · Tool Use</p>
      </div>
      <div class="workspace-top-right">
        <span class="route-badge" id="routeBadge"></span>
        <div class="status-chip" id="statusChip">
          <span class="status-dot" id="statusDot"></span>
          <span id="status">準備完成，可以開始聊天。</span>
        </div>
      </div>
    </div>

    <section class="chat-area" id="chat">
      <div class="chat-stack" id="chatStack">
        <div class="welcome" id="welcomeCard">
          <h3>歡迎使用 My ChatGPT Studio v2</h3>
          <p>
            <strong>新功能</strong>：<br>
            🧠 <strong>長期記憶</strong> — AI 自動從對話中提取重要事實，並在下次對話中記住你。<br>
            🖼 <strong>多模態</strong> — 點擊 📎 上傳圖片（支援 Gemini）。<br>
            🧭 <strong>Auto Routing</strong> — 自動根據問題選擇最佳模型（在設定中開啟）。<br>
            🔧 <strong>Tool Use</strong> — AI 可即時查詢時間、計算、搜尋網路、儲存記憶。
          </p>
        </div>
      </div>
    </section>

    <div class="composer">
      <div class="composer-shell">
        <div class="composer-box">
          <div class="image-preview-area" id="imagePreviewArea"></div>
          <div class="composer-inner">
            <textarea id="userInput" placeholder="輸入訊息，或貼上 / 拖放圖片…" oninput="updateComposerMeta()" onpaste="handlePaste(event)"></textarea>
            <label class="img-upload-btn" title="上傳圖片 (支援 Gemini)">
              📎
              <input type="file" id="imageInput" accept="image/*" multiple style="display:none" onchange="handleImageUpload(event)">
            </label>
          </div>
          <div class="composer-meta">
            <span id="charCount">0 字</span>
            <span id="imageCount"></span>
          </div>
        </div>
        <div class="composer-actions">
          <button type="button" class="btn-primary" onclick="sendMessage()">送出 / Streaming</button>
          <button type="button" class="btn-secondary" onclick="stopStream()">停止</button>
          <button type="button" class="btn-danger" onclick="clearInput()">清空輸入</button>
          <div class="tiny">API Key 僅存在目前頁面。啟用工具後初次回覆會稍慢（tool-call loop）。</div>
        </div>
      </div>
    </div>
  </main>
</div>

<script>
const MODEL_PRESETS = {
  gemini: [
    "gemini-2.5-pro",      // 推薦：長上下文、推理、多模態
    "gemini-2.5-flash",    // 替代：更快、更便宜
  ],
  nvidia: [
    "nvidia/llama-3.3-nemotron-super-49b-v1.5",  // 推薦：通用聊天、推理
    "meta/llama-3.1-70b-instruct",               // 替代：Meta Llama
  ],
};
const PROVIDER_LABELS = {gemini:"Gemini",nvidia:"NVIDIA NIM"};

marked.setOptions({breaks:true,gfm:true});

let currentController = null;
let sessionId  = localStorage.getItem("single_file_chat_session") || crypto.randomUUID();
let userId     = "default";
let lastQuestion = "";
let favoriteSessionIds = new Set();
let pendingImages = [];   // [{data, media_type, name}]
let lastToolRowId = null;

localStorage.setItem("single_file_chat_session", sessionId);
document.getElementById("session_id").textContent = sessionId;

// ── Theme ──────────────────────────────────────────────────────────────────────
function setTheme(theme){
  document.body.setAttribute("data-theme", theme);
  localStorage.setItem("chat_theme", theme);
  document.getElementById("themeToggle").textContent = theme === "dark" ? "Dark" : "Light";
}
function initTheme(){
  const stored = localStorage.getItem("chat_theme");
  const sys    = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
  setTheme(stored || (sys ? "light" : "dark"));
}
function toggleTheme(){
  setTheme(document.body.getAttribute("data-theme") === "dark" ? "light" : "dark");
}

// ── Model preset ───────────────────────────────────────────────────────────────
function loadModelPreset(){
  const p = document.getElementById("provider").value;
  const s = document.getElementById("modelPreset");
  s.innerHTML = "";
  MODEL_PRESETS[p].forEach(m => {
    const o = document.createElement("option"); o.value = o.textContent = m; s.appendChild(o);
  });
  document.getElementById("model").value = MODEL_PRESETS[p][0];
  document.getElementById("providerBadge").textContent = PROVIDER_LABELS[p] || p;
}
function applyPreset(){ document.getElementById("model").value = document.getElementById("modelPreset").value; }

// ── Status ─────────────────────────────────────────────────────────────────────
function setStatus(msg, cls="ok"){
  document.getElementById("status").textContent = msg;
  const dot = document.getElementById("statusDot");
  dot.className = "status-dot";
  if(cls === "error") dot.classList.add("error");
  else if(cls === "warn") dot.classList.add("warn");
}

// ── Misc ───────────────────────────────────────────────────────────────────────
function ensureWelcomeHidden(){ const w=document.getElementById("welcomeCard"); if(w) w.style.display="none"; }
function escapeHtml(t){ const d=document.createElement("div"); d.textContent=t||""; return d.innerHTML; }
function formatSessionTime(iso){
  if(!iso) return "剛剛";
  const dt=new Date(iso), diff=Date.now()-dt.getTime(), min=Math.floor(diff/60000);
  if(min<1) return "剛剛"; if(min<60) return `${min} 分鐘前`;
  const h=Math.floor(min/60); if(h<24) return `${h} 小時前`;
  const d=Math.floor(h/24); if(d<7) return `${d} 天前`;
  return `${dt.getMonth()+1}/${dt.getDate()}`;
}
function updateComposerMeta(){
  document.getElementById("charCount").textContent = `${document.getElementById("userInput").value.length} 字`;
  document.getElementById("imageCount").textContent = pendingImages.length ? `📎 ${pendingImages.length} 張圖片` : "";
}
function clearInput(){
  document.getElementById("userInput").value="";
  pendingImages=[];
  renderImagePreviews();
  updateComposerMeta();
}

// ── Image handling ─────────────────────────────────────────────────────────────
function handleImageUpload(event){
  Array.from(event.target.files).forEach(f => readImageFile(f));
  event.target.value="";
}
function handlePaste(event){
  const items = (event.clipboardData||window.clipboardData).items;
  for(const item of items){
    if(item.type.startsWith("image/")){
      const blob = item.getAsFile();
      if(blob) readImageFile(blob);
      event.preventDefault();
    }
  }
}
function readImageFile(file){
  const reader = new FileReader();
  reader.onload = e => {
    const b64 = e.target.result.split(",")[1];
    pendingImages.push({data:b64, media_type: file.type||"image/png", name: file.name||"image.png"});
    renderImagePreviews();
    updateComposerMeta();
  };
  reader.readAsDataURL(file);
}
function removeImage(i){ pendingImages.splice(i,1); renderImagePreviews(); updateComposerMeta(); }
function renderImagePreviews(){
  const area = document.getElementById("imagePreviewArea");
  area.innerHTML="";
  pendingImages.forEach((img,i)=>{
    const div=document.createElement("div"); div.className="img-thumb";
    div.innerHTML=`<img src="data:${img.media_type};base64,${img.data}" alt="${escapeHtml(img.name)}">
      <button class="img-thumb-del" onclick="removeImage(${i})">×</button>`;
    area.appendChild(div);
  });
}

// ── Param sliders ──────────────────────────────────────────────────────────────
function bindParamControl(baseId, fmt){
  const n=document.getElementById(baseId), r=document.getElementById(`${baseId}_range`), d=document.getElementById(`${baseId}_display`);
  if(!n||!r||!d) return;
  const clamp=v=>{let x=Number(v);if(isNaN(x))x=Number(n.value)||0;if(n.min!=="")x=Math.max(Number(n.min),x);if(n.max!=="")x=Math.min(Number(n.max),x);return x;};
  const sync=v=>{const x=clamp(v);n.value=r.value=x;d.textContent=fmt?fmt(x):x;};
  r.addEventListener("input",()=>sync(r.value));
  n.addEventListener("input",()=>{ if(n.value==="") return; sync(n.value); });
  n.addEventListener("change",()=>sync(n.value));
  sync(n.value);
}

// ── Chat message rendering ─────────────────────────────────────────────────────
function createMessage(role, text, meta={}){
  ensureWelcomeHidden();
  const chat=document.getElementById("chat"), stack=document.getElementById("chatStack");
  const row=document.createElement("div"); row.className=`msg ${role}`;
  if(meta.messageId) row.dataset.messageId=meta.messageId;
  const av=document.createElement("div"); av.className=`avatar ${role}`;
  av.textContent = role==="user"?"U": role==="assistant"?"AI": role==="tool"?"🔧":"SYS";
  const bbl=document.createElement("div"); bbl.className="bubble";
  bbl.rawText=text||"";
  const cnt=document.createElement("div"); cnt.className="bubble-content"; cnt.rawText=text||"";
  if(role==="assistant"||role==="tool") cnt.innerHTML=marked.parse(text||"");
  else cnt.textContent=text;
  bbl.appendChild(cnt); row.appendChild(av); row.appendChild(bbl);
  stack.appendChild(row);
  chat.scrollTop=chat.scrollHeight;
  return cnt;
}

function createToolCallBubble(toolName, args){
  ensureWelcomeHidden();
  const chat=document.getElementById("chat"), stack=document.getElementById("chatStack");
  const rowId="tc-"+crypto.randomUUID();
  const row=document.createElement("div"); row.className="msg tool"; row.id=rowId;
  const av=document.createElement("div"); av.className="avatar tool"; av.textContent="🔧";
  const bbl=document.createElement("div"); bbl.className="bubble";
  bbl.innerHTML=`<div class="tool-call-name">🔧 Tool: ${escapeHtml(toolName)}</div>
    <div class="tool-call-args">${escapeHtml(JSON.stringify(args,null,2))}</div>
    <div class="tool-call-result pending" id="res-${rowId}">⏳ 執行中…</div>`;
  row.appendChild(av); row.appendChild(bbl); stack.appendChild(row);
  chat.scrollTop=chat.scrollHeight;
  return rowId;
}

function updateToolResult(rowId, result){
  const el=document.getElementById(`res-${rowId}`);
  if(el){ el.className="tool-call-result"; el.textContent=`✅ ${result}`; }
}

function renderSessionMessages(messages){
  const stack=document.getElementById("chatStack");
  stack.innerHTML="";
  if(!messages||!messages.length){
    stack.innerHTML=`<div class="welcome" id="welcomeCard"><h3>已切換對話</h3></div>`;
    return;
  }
  messages.forEach(m=>createMessage(m.role,m.content,{messageId:m.id||""}));
}

// ── Payload ────────────────────────────────────────────────────────────────────
function getPayload(){
  let extra={};
  const raw=(document.getElementById("extra_json").value||"").trim();
  if(raw){ try{ extra=JSON.parse(raw); }catch{ throw new Error("額外 JSON 參數格式錯誤"); } }
  return {
    user_id: userId, session_id: sessionId,
    provider: document.getElementById("provider").value,
    model: document.getElementById("model").value.trim(),
    user_message: document.getElementById("userInput").value,
    system_prompt: document.getElementById("systemPrompt").value,
    temperature: parseFloat(document.getElementById("temperature").value),
    top_p: parseFloat(document.getElementById("top_p").value),
    max_tokens: parseInt(document.getElementById("max_tokens").value,10),
    memory_turns: parseInt(document.getElementById("memory_turns").value,10),
    extra_params: extra,
    tools_enabled: !!(document.getElementById("toolsEnabled")||{}).checked,
    auto_routing:  !!(document.getElementById("autoRouting")||{}).checked,
    images: pendingImages,
    api_keys:{
      gemini:    document.getElementById("gemini_key").value.trim(),
      nvidia:    document.getElementById("nvidia_key").value.trim(),
    },
  };
}

// ── Send message ───────────────────────────────────────────────────────────────
async function sendMessage(){
  try{
    const payload=getPayload();
    if(!payload.user_message.trim()){ setStatus("請先輸入訊息。","error"); return; }
    lastQuestion=payload.user_message;
    const pendUid=crypto.randomUUID(), pendAid=crypto.randomUUID();
    // Show user message with image thumbnails
    const userText = payload.user_message + (pendingImages.length ? `\n\n📎 ${pendingImages.length} 張圖片` : "");
    createMessage("user", userText, {messageId: pendUid});
    const aiBubble=createMessage("assistant","",{messageId:pendAid});
    setStatus("串流中…","warn");

    // Reset route badge
    const rb=document.getElementById("routeBadge"); rb.textContent=""; rb.classList.remove("visible");

    document.getElementById("userInput").value="";
    pendingImages=[]; renderImagePreviews(); updateComposerMeta();

    currentController=new AbortController();
    const resp=await fetch("/chat_stream",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload),signal:currentController.signal});
    if(!resp.ok){ const t=await resp.text(); aiBubble.textContent="Error: "+t; setStatus("請求失敗","error"); return; }

    const reader=resp.body.getReader(), decoder=new TextDecoder();
    let buf=""; lastToolRowId=null;
    let modelInfo=""; // 記錄模型資訊

    while(true){
      const{value,done}=await reader.read(); if(done) break;
      buf+=decoder.decode(value,{stream:true});
      const lines=buf.split("\n"); buf=lines.pop();
      for(const line of lines){
        if(!line.trim()) continue;
        let obj; try{ obj=JSON.parse(line); }catch{ continue; }
        if(obj.type==="delta"){
          // 如果還沒有添加模型資訊，先添加
          if(modelInfo && !aiBubble.rawText.startsWith("*使用模型")){
            aiBubble.rawText = modelInfo + "\n\n" + aiBubble.rawText;
          }
          aiBubble.rawText+=obj.text;
          aiBubble.innerHTML=marked.parse(aiBubble.rawText);
          document.getElementById("chat").scrollTop=document.getElementById("chat").scrollHeight;
        } else if(obj.type==="tool_call"){
          lastToolRowId=createToolCallBubble(obj.name,obj.args||{});
        } else if(obj.type==="tool_result"){
          if(lastToolRowId) updateToolResult(lastToolRowId, obj.result||""); lastToolRowId=null;
        } else if(obj.type==="route_info"){
          rb.textContent=obj.reason||`${obj.provider}/${obj.model}`; rb.classList.add("visible");
          // 記錄模型資訊，用於在回答中顯示
          modelInfo = `*使用模型：${obj.reason}*`;
        } else if(obj.type==="error"){
          aiBubble.rawText+="\n\n**[Error]** "+obj.message;
          aiBubble.innerHTML=marked.parse(aiBubble.rawText);
          setStatus(obj.message,"error");
        } else if(obj.type==="done"){
          if(obj.user_message_id){ const r=document.querySelector(`.msg[data-message-id="${pendUid}"]`); if(r) r.dataset.messageId=obj.user_message_id; }
          if(obj.assistant_message_id){ const r=document.querySelector(`.msg[data-message-id="${pendAid}"]`); if(r) r.dataset.messageId=obj.assistant_message_id; }
          setStatus("完成。","ok"); loadSessions(); loadFavorites(); loadMemories();
        }
      }
    }
  }catch(err){ setStatus(err.message||String(err),"error"); }
  finally{ currentController=null; }
}

function stopStream(){ if(currentController){ currentController.abort(); currentController=null; setStatus("已停止串流。","warn"); } }

// ── Memory ─────────────────────────────────────────────────────────────────────
async function loadMemories(){
  try{
    const r=await fetch("/list_memories",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId})});
    const data=await r.json();
    const list=document.getElementById("memoriesList");
    document.getElementById("memoriesCount").textContent=data.memories.length;
    list.innerHTML="";
    if(!data.memories.length){
      list.innerHTML='<div class="sidebar-empty-mini">暫無記憶。對話後自動提取，或手動新增。</div>'; return;
    }
    data.memories.slice().reverse().forEach(m=>{
      const div=document.createElement("div"); div.className="memory-item";
      div.innerHTML=`<p class="memory-item-text">${escapeHtml(m.content)}</p>
        <div class="memory-item-foot">
          <span class="memory-item-meta">${m.tags||""} · ${m.source||"auto"} · ${formatSessionTime(m.created_at)}</span>
          <button class="session-item-compact-delete" onclick="deleteMemory('${m.id}')">×</button>
        </div>`;
      list.appendChild(div);
    });
  }catch{ document.getElementById("memoriesList").innerHTML='<div class="sidebar-empty-mini">載入失敗。</div>'; }
}

async function deleteMemory(id){
  await fetch("/delete_memory",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId,memory_id:id})});
  loadMemories();
}

async function addManualMemory(){
  const inp=document.getElementById("manualMemoryInput");
  const content=(inp.value||"").trim(); if(!content) return;
  await fetch("/add_memory",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId,content,tags:"manual"})});
  inp.value=""; loadMemories();
}

async function clearAllMemories(){
  if(!confirm("確定要清除所有長期記憶？")) return;
  await fetch("/clear_memories",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId})});
  loadMemories(); setStatus("長期記憶已清除。","ok");
}

// ── Session management ─────────────────────────────────────────────────────────
async function loadFavorites(){
  try{
    const r=await fetch("/list_favorites",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId})});
    const data=await r.json();
    const fl=document.getElementById("favoritesList"); document.getElementById("favoritesCount").textContent=data.favorites.length;
    fl.innerHTML="";
    if(!data.favorites.length){ fl.innerHTML='<div class="sidebar-empty-mini">尚未收藏任何對話。</div>'; return; }
    favoriteSessionIds=new Set(data.favorites.map(x=>x.session_id));
    data.favorites.forEach(item=>{
      const div=document.createElement("div"); div.className="favorite-item";
      div.innerHTML=`<div class="favorite-item-top"><span class="favorite-item-session">${escapeHtml(item.session_title||"未命名")}</span><span class="favorite-item-time">${formatSessionTime(item.updated_at||item.created_at)}</span></div>
        <p class="favorite-item-snippet">${escapeHtml(item.preview||"尚無內容")}</p>`;
      div.addEventListener("click",()=>switchSession(item.session_id));
      fl.appendChild(div);
    });
  }catch{ document.getElementById("favoritesList").innerHTML='<div class="sidebar-empty-mini">收藏載入失敗。</div>'; }
}

async function toggleFavorite(sid=sessionId){
  try{
    const r=await fetch("/toggle_favorite",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId,session_id:sid})});
    const data=await r.json();
    if(!r.ok) throw new Error(data.error||"失敗");
    const btn=document.querySelector(`.favorite-toggle[data-session-id="${sid}"]`);
    if(data.is_favorite){ favoriteSessionIds.add(sid); if(btn){btn.classList.add("active");btn.textContent="★ 已收藏對話";} }
    else{ favoriteSessionIds.delete(sid); if(btn){btn.classList.remove("active");btn.textContent="☆ 收藏對話";} }
    await loadFavorites(); await loadSessions();
  }catch(e){ setStatus(e.message||String(e),"error"); }
}

async function searchHistory(keyword){
  const sr=document.getElementById("searchResults"),sc=document.getElementById("searchResultCount");
  const kw=(keyword||"").trim();
  if(!kw){ sc.textContent="0"; sr.innerHTML='<div class="sidebar-empty-mini">輸入關鍵字搜尋歷史。</div>'; return; }
  try{
    const r=await fetch("/search_messages",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId,keyword:kw})});
    const data=await r.json(); sc.textContent=data.results.length; sr.innerHTML="";
    if(!data.results.length){ sr.innerHTML=`<div class="sidebar-empty-mini">找不到「${escapeHtml(kw)}」。</div>`; return; }
    data.results.forEach(item=>{
      const div=document.createElement("div"); div.className="search-result-item";
      div.innerHTML=`<div class="search-result-top"><span class="search-result-session">${escapeHtml(item.session_title||"未命名")}</span><span class="search-result-time">${formatSessionTime(item.created_at)}</span></div>
        <p class="search-result-snippet">${item.snippet_html||""}</p>`;
      div.addEventListener("click",()=>switchSession(item.session_id,item.message_id));
      sr.appendChild(div);
    });
  }catch{ sr.innerHTML='<div class="sidebar-empty-mini">搜尋失敗。</div>'; }
}
function handleSearchInput(e){ searchHistory(e.target.value); }
function clearSearch(){ document.getElementById("historySearchInput").value=""; searchHistory(""); }

function scrollToMessage(id){ if(!id) return; const r=document.querySelector(`.msg[data-message-id="${id}"]`); if(r) r.scrollIntoView({behavior:"smooth",block:"center"}); }

function newSession(){
  fetch("/create_session",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId})})
    .then(r=>r.json()).then(data=>{
      sessionId=data.session_id;
      localStorage.setItem("single_file_chat_session",sessionId);
      document.getElementById("session_id").textContent=sessionId;
      document.getElementById("chatStack").innerHTML=`<div class="welcome" id="welcomeCard"><h3>已建立新對話</h3></div>`;
      setStatus("已建立新對話。","ok"); loadSessions();
    }).catch(()=>setStatus("創建失敗","error"));
}

async function clearMemory(){
  const r=await fetch("/clear_memory",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session_id:sessionId})});
  const data=await r.json(); setStatus(data.message||"已清空短期記憶。","ok");
}

async function loadSessions(){
  try{
    const r=await fetch("/list_sessions",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId})});
    const data=await r.json();
    const lc=document.getElementById("sessionsListCompact"); document.getElementById("sessionCount").textContent=data.sessions.length;
    lc.innerHTML="";
    if(!data.sessions.length){
      lc.innerHTML=`<div class="sessions-empty"><p class="sessions-empty-title">還沒有歷史對話</p><p class="sessions-empty-copy">建立新對話後會顯示在這裡。</p></div>`; return;
    }
    data.sessions.forEach(s=>{
      const div=document.createElement("div"); div.className=`session-item-compact ${s.id===sessionId?"active":""}`;
      const main=document.createElement("div"); main.className="session-item-compact-main";
      const title=document.createElement("p"); title.className="session-item-compact-title"; title.textContent=s.title||"未命名對話"; title.title=s.title||"未命名"; title.addEventListener("click",()=>switchSession(s.id));
      const del=document.createElement("button"); del.className="session-item-compact-delete"; del.type="button"; del.textContent="×"; del.title="刪除"; del.addEventListener("click",e=>{e.stopPropagation();deleteSession(s.id);});
      const fav=document.createElement("button"); fav.className=`favorite-toggle ${s.is_favorite?"active":""}`; fav.type="button"; fav.dataset.sessionId=s.id; fav.textContent=s.is_favorite?"★ 已收藏":"☆ 收藏"; fav.addEventListener("click",async e=>{e.stopPropagation();await toggleFavorite(s.id);});
      main.appendChild(title); main.appendChild(del);
      const meta=document.createElement("div"); meta.className="session-item-compact-meta";
      const stat=document.createElement("span"); stat.className="session-item-compact-stat"; stat.textContent=`${Math.floor((s.msg_count||0)/2)} 則`;
      const tm=document.createElement("span"); tm.className="session-item-compact-time"; tm.textContent=formatSessionTime(s.updated_at||s.created_at);
      meta.appendChild(stat); meta.appendChild(tm); meta.appendChild(fav);
      div.appendChild(main); div.appendChild(meta);
      div.addEventListener("click",()=>switchSession(s.id));
      lc.appendChild(div);
    });
  }catch{}
}

async function switchSession(newId, targetMsgId){
  sessionId=newId; localStorage.setItem("single_file_chat_session",sessionId);
  document.getElementById("session_id").textContent=sessionId;
  try{
    const r=await fetch("/load_session",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId,session_id:sessionId})});
    const data=await r.json(); renderSessionMessages(data.messages||[]);
    if(targetMsgId) setTimeout(()=>scrollToMessage(targetMsgId),80);
  }catch(e){ console.error(e); }
  setStatus("已切換對話。","ok"); loadSessions(); loadFavorites();
}

async function deleteSession(id){
  if(!confirm("確定要刪除此對話？")) return;
  await fetch("/delete_session",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId,session_id:id})});
  if(id===sessionId) newSession();
  loadSessions();
}

async function exportChat(fmt){
  const r=await fetch("/export_chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({user_id:userId,session_id:sessionId,format:fmt})});
  const data=await r.json();
  const ext=fmt==="json"?".json":fmt==="md"?".md":".txt";
  const url=URL.createObjectURL(new Blob([data.content],{type:"text/plain"}));
  const a=document.createElement("a"); a.href=url; a.download=data.filename+ext; a.click(); URL.revokeObjectURL(url);
}

async function regenerateResponse(){
  if(!lastQuestion){ setStatus("沒有可重新生成的問題。","error"); return; }
  document.getElementById("userInput").value=lastQuestion;
  const cnts=document.querySelectorAll(".msg.assistant .bubble-content");
  if(cnts.length){ cnts[cnts.length-1].rawText=""; cnts[cnts.length-1].innerHTML="重新生成中…"; }
  await sendMessage();
}

// ── Init ───────────────────────────────────────────────────────────────────────
initTheme();
loadModelPreset();
updateComposerMeta();
bindParamControl("temperature", v=>v.toFixed(1));
bindParamControl("top_p",       v=>v.toFixed(2).replace(/\.00$/,".0"));
bindParamControl("max_tokens",  v=>String(Math.round(v)));
searchHistory("");
loadSessions();
loadFavorites();
loadMemories();
</script>
</body>
</html>
'''


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/health")
def health():
    return jsonify({"ok": True})


@app.route("/clear_memory", methods=["POST"])
def clear_memory():
    data = request.get_json(force=True)
    sid  = data.get("session_id")
    if sid in SESSIONS:
        SESSIONS[sid]["messages"] = []
    return jsonify({"ok": True, "message": "已清空短期記憶。"})


@app.route("/chat_stream", methods=["POST"])
def chat_stream():
    data           = request.get_json(force=True)
    user_id        = data.get("user_id", "default")
    session_id     = data.get("session_id") or str(uuid.uuid4())
    provider       = (data.get("provider") or "gemini").strip().lower()
    model          = (data.get("model") or "").strip()
    user_message   = data.get("user_message") or ""
    system_prompt  = data.get("system_prompt") or ""
    temperature    = float(data.get("temperature", 0.7))
    top_p          = float(data.get("top_p", 1.0))
    max_tokens     = int(data.get("max_tokens", 1024))
    memory_turns   = int(data.get("memory_turns", 6))
    extra_params   = data.get("extra_params") or {}
    api_keys       = data.get("api_keys") or {}
    tools_enabled  = bool(data.get("tools_enabled", False))
    auto_routing   = bool(data.get("auto_routing", False))
    images         = data.get("images") or []   # [{data, media_type, name}]

    if not model:           return Response("model is required",        status=400)
    if not user_message.strip(): return Response("user_message is required", status=400)

    api_key = get_provider_key(api_keys, provider)
    if not api_key:
        return Response(f"Missing API key for provider: {provider}", status=400)

    session_record = ensure_session_record(user_id, session_id, user_message)
    normalize_session_messages(session_record)
    session = SESSIONS[session_id]
    history = trim_memory(session["messages"], memory_turns)

    def generate():
        nonlocal api_key, provider, model
        full_text, visible_text = "", ""
        tf = StreamingThinkingFilter()

        try:
            # ── Long-term memory injection ──────────────────
            mem_ctx = get_memory_context(user_id)
            enhanced_sys = system_prompt
            if mem_ctx:
                enhanced_sys = f"{system_prompt}\n\n{mem_ctx}".strip() if system_prompt else mem_ctx

            # ── Auto routing ────────────────────────────────
            if auto_routing:
                act_provider, act_model, reason = auto_route(user_message, bool(images), api_keys, provider, model)
                new_key = get_provider_key(api_keys, act_provider)
                if new_key:  # only switch if we have a key for it
                    provider, model, api_key = act_provider, act_model, new_key
                    yield json_line({"type": "route_info", "provider": provider, "model": model, "reason": reason})

            # ── Build messages ──────────────────────────────
            msgs = []
            if enhanced_sys.strip():
                msgs.append({"role": "system", "content": enhanced_sys.strip()})
            msgs.extend(history)
            msgs.append({"role": "user", "content": user_message})

            # ── Stream ──────────────────────────────────────
            for event_type, event_data in provider_stream(
                provider, api_key, model, msgs, enhanced_sys,
                temperature, top_p, max_tokens, extra_params,
                tools_enabled, user_id, images or None,
            ):
                if event_type == "text":
                    full_text += event_data
                    filtered = tf.feed(event_data)
                    if filtered:
                        visible_text += filtered
                        yield json_line({"type": "delta", "text": filtered})
                elif event_type in ("tool_call", "tool_result", "route_info"):
                    yield json_line({"type": event_type, **event_data})
                elif event_type == "error":
                    yield json_line({"type": "error", "message": event_data})

            tail = tf.flush()
            if tail:
                visible_text += tail
                yield json_line({"type": "delta", "text": tail})

            # ── Persist ─────────────────────────────────────
            cleaned = remove_thinking_blocks(full_text) or visible_text
            session["messages"] = trim_memory(
                history + [{"role": "user", "content": user_message}, {"role": "assistant", "content": cleaned}],
                memory_turns,
            )
            user_msg      = make_message("user",      user_message)
            assistant_msg = make_message("assistant", cleaned)
            session_record["messages"].append(user_msg)
            session_record["messages"].append(assistant_msg)
            session_record["updated_at"] = datetime.now().isoformat()
            if not session_record.get("title") or session_record["title"].startswith("對話 "):
                session_record["title"] = make_session_title(user_message, session_record.get("created_at"))

            # ── Async memory extraction ──────────────────────
            async_extract_memories(user_id, provider, api_key, model, user_message, cleaned)

            yield json_line({"type": "done", "user_message_id": user_msg["id"], "assistant_message_id": assistant_msg["id"]})

        except GeneratorExit:
            pass
        except Exception as exc:
            yield json_line({"type": "error",  "message": str(exc)})
            yield json_line({"type": "done"})

    return Response(generate(), content_type="application/x-ndjson; charset=utf-8")


# ── Memory routes ──────────────────────────────────────────────────────────────
@app.route("/list_memories", methods=["POST"])
def list_memories():
    data = request.get_json(force=True)
    uid  = data.get("user_id", "default")
    return jsonify({"memories": LONG_TERM_MEMORY.get(uid, [])})


@app.route("/add_memory", methods=["POST"])
def add_memory():
    data    = request.get_json(force=True)
    uid     = data.get("user_id", "default")
    content = (data.get("content") or "").strip()
    tags    = (data.get("tags") or "").strip()
    if not content:
        return jsonify({"error": "content required"}), 400
    LONG_TERM_MEMORY[uid].append({
        "id": str(uuid.uuid4()), "content": content[:300], "tags": tags,
        "created_at": datetime.now().isoformat(), "source": "manual",
    })
    return jsonify({"ok": True})


@app.route("/delete_memory", methods=["POST"])
def delete_memory():
    data  = request.get_json(force=True)
    uid   = data.get("user_id", "default")
    mid   = data.get("memory_id")
    mems  = LONG_TERM_MEMORY.get(uid, [])
    LONG_TERM_MEMORY[uid] = [m for m in mems if m.get("id") != mid]
    return jsonify({"ok": True})


@app.route("/clear_memories", methods=["POST"])
def clear_memories():
    data = request.get_json(force=True)
    uid  = data.get("user_id", "default")
    LONG_TERM_MEMORY[uid] = []
    return jsonify({"ok": True})


# ── Session routes (unchanged) ─────────────────────────────────────────────────
@app.route("/list_sessions", methods=["POST"])
def list_sessions():
    data     = request.get_json(force=True)
    uid      = data.get("user_id", "default")
    sessions = ALL_SESSIONS.get(uid, {})
    result   = []
    for sid, info in sessions.items():
        result.append({
            "id": sid, "title": info.get("title", "無標題"),
            "created_at": info.get("created_at"), "updated_at": info.get("updated_at", info.get("created_at")),
            "msg_count": len(normalize_session_messages(info)), "is_favorite": bool(info.get("is_favorite", False)),
        })
    result.sort(key=lambda x: x.get("updated_at") or x.get("created_at") or "", reverse=True)
    return jsonify({"sessions": result})


@app.route("/load_session", methods=["POST"])
def load_session():
    data     = request.get_json(force=True)
    uid      = data.get("user_id", "default")
    sid      = data.get("session_id")
    sess_data = ALL_SESSIONS.get(uid, {}).get(sid)
    if not sess_data:
        return jsonify({"messages": []})
    msgs = normalize_session_messages(sess_data)
    SESSIONS[sid] = {"messages": build_memory_messages(msgs)}
    return jsonify({"messages": msgs})


@app.route("/ensure_session", methods=["POST"])
def ensure_session():
    data = request.get_json(force=True)
    uid  = data.get("user_id", "default")
    sid  = data.get("session_id") or str(uuid.uuid4())
    sess = ensure_session_record(uid, sid)
    msgs = normalize_session_messages(sess)
    SESSIONS.setdefault(sid, {"messages": build_memory_messages(msgs)})
    return jsonify({"session_id": sid})


@app.route("/create_session", methods=["POST"])
def create_session():
    data = request.get_json(force=True)
    uid  = data.get("user_id", "default")
    sid  = str(uuid.uuid4())
    now  = datetime.now().isoformat()
    ALL_SESSIONS[uid][sid] = {"messages": [], "is_favorite": False, "created_at": now, "updated_at": now, "title": make_session_title("", now)}
    SESSIONS[sid] = {"messages": []}
    return jsonify({"session_id": sid})


@app.route("/delete_session", methods=["POST"])
def delete_session():
    data = request.get_json(force=True)
    uid  = data.get("user_id", "default")
    sid  = data.get("session_id")
    if sid in ALL_SESSIONS[uid]: del ALL_SESSIONS[uid][sid]
    if sid in SESSIONS: del SESSIONS[sid]
    return jsonify({"ok": True})


@app.route("/export_chat", methods=["POST"])
def export_chat():
    data   = request.get_json(force=True)
    uid    = data.get("user_id", "default")
    sid    = data.get("session_id")
    fmt    = data.get("format", "txt")
    sess   = ALL_SESSIONS.get(uid, {}).get(sid)
    if not sess: return jsonify({"error": "Session not found"}), 404
    msgs   = normalize_session_messages(sess)
    title  = sess.get("title", "Chat")
    if fmt == "json":
        content = json.dumps({"title": title, "created_at": sess.get("created_at"), "messages": msgs}, ensure_ascii=False, indent=2)
    elif fmt == "md":
        content = f"# {title}\n" + "".join(f"\n## {m.get('role','').upper()}\n\n{m.get('content','')}" for m in msgs)
    else:
        content = f"{title}\n{'='*50}" + "".join(f"\n\n[{m.get('role','').upper()}]\n{m.get('content','')}" for m in msgs)
    return jsonify({"content": content, "filename": title})


@app.route("/search_messages", methods=["POST"])
def search_messages():
    data    = request.get_json(force=True)
    uid     = data.get("user_id", "default")
    keyword = (data.get("keyword") or "").strip()
    if not keyword: return jsonify({"results": []})
    results = []
    for sid, info in ALL_SESSIONS.get(uid, {}).items():
        for msg in normalize_session_messages(info):
            if keyword.lower() not in (msg.get("content") or "").lower(): continue
            results.append({
                "session_id": sid, "session_title": info.get("title", "無標題"),
                "message_id": msg.get("id"), "role": msg.get("role"),
                "created_at": msg.get("created_at", info.get("updated_at")),
                "snippet_html": build_search_snippet(msg.get("content", ""), keyword),
            })
    results.sort(key=lambda x: x.get("created_at") or "", reverse=True)
    return jsonify({"results": results[:50]})


@app.route("/toggle_favorite", methods=["POST"])
def toggle_favorite():
    data = request.get_json(force=True)
    uid  = data.get("user_id", "default")
    sid  = data.get("session_id")
    sess = ALL_SESSIONS.get(uid, {}).get(sid)
    if not sess: return jsonify({"error": "Session not found"}), 404
    is_fav = not bool(sess.get("is_favorite", False))
    sess["is_favorite"] = is_fav
    sess["updated_at"]  = datetime.now().isoformat()
    return jsonify({"ok": True, "is_favorite": is_fav})


@app.route("/list_favorites", methods=["POST"])
def list_favorites():
    data  = request.get_json(force=True)
    uid   = data.get("user_id", "default")
    favs  = []
    for sid, info in ALL_SESSIONS.get(uid, {}).items():
        if not info.get("is_favorite"): continue
        msgs    = normalize_session_messages(info)
        preview = next((m.get("content", "") for m in msgs if (m.get("content") or "").strip()), "")
        favs.append({"session_id": sid, "session_title": info.get("title", "無標題"), "preview": preview[:140],
                     "created_at": info.get("created_at"), "updated_at": info.get("updated_at", info.get("created_at"))})
    favs.sort(key=lambda x: x.get("updated_at") or x.get("created_at") or "", reverse=True)
    return jsonify({"favorites": favs[:50]})


if __name__ == "__main__":
    print("* Open http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)