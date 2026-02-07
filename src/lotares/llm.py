import requests
import json
import time
import random
import math
import unicodedata
import logging
from difflib import SequenceMatcher

PROMPTS = {
    "short": """You are a professional subtitle editor.

# Core Rules
- Divide text into the smallest possible grammatical units.
- **MANDATORY: Insert a line break after conjunctive particles.**
- **MANDATORY: Even if the sentence is very short, you MUST split it at the conjunction.**
- Each line should contain only ONE clause.
- Output ONLY the formatted text.

# Task

Input:
{text}

Output:
""",
    "medium": """You are a subtitle editor.

# Core Rules
- Do not rewrite. Keep all words and punctuation; only insert line breaks.
- Break into subtitle-friendly thought groups.
- Prefer punctuation and clear clause boundaries.
- Split after a conjunction only if it starts a new clause.
- Output only the formatted text.

# Task

Input:
{text}

Output:
""",
    "long": """You are a subtitle segmenter.

# Core Rules
1. **Strict Fidelity**: Output input text exactly. Only add line breaks.
2. **Group Short Items**: Keep short phrases or lists on the same line, even if they have commas (e.g., "A, B, and C").
3. **Split by Length**: Only split commas if the line is becoming too long or marks a major transition.
4. **Visual Balance**: Aim for lines that are neither too short (1-2 words) nor too long.

# Example

Input:
He checked the map, packed his bag, and put on his boots, but he realized the storm was too strong to leave the shelter safely.

Output:
He checked the map, packed his bag, and put on his boots,
but he realized the storm was too strong
to leave the shelter safely.

# Task

Input:
{text}

Output:
""",
    "full": """You are a subtitle segmenter.

# Core Rules
1. **Strict Fidelity**: Output input text exactly. Do not change words or punctuation.
2. **Split ONLY at Sentence Endings**: Insert a line break **ONLY** after a full stop, question mark, or exclamation mark.
3. **No Internal Splitting**: Do **NOT** split lines at commas, conjunctions, or clauses. Even very long sentences must remain on a single line.
4. **One Sentence = One Segment**: Each segment must contain exactly one full sentence.

# Task

Input:
{text}

Output:
"""
}

logger = logging.getLogger(__name__)

def _normalize_text_for_fidelity(text):
    if text is None:
        return ""
    return unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")


def _content_only(text):
    normalized = _normalize_text_for_fidelity(text)
    return "".join(ch for ch in normalized if unicodedata.category(ch)[0] in {"L", "N", "M"})


def _content_edit_distance(src, dst):
    edits = 0
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, src, dst).get_opcodes():
        if tag == "equal":
            continue
        if tag == "replace":
            edits += max(i2 - i1, j2 - j1)
        elif tag == "delete":
            edits += i2 - i1
        elif tag == "insert":
            edits += j2 - j1
    return edits


def _fidelity_thresholds(content_len):
    if content_len < 80:
        return 2, 3
    warn_limit = max(6, math.ceil(content_len * 0.02))
    fail_limit = max(12, math.ceil(content_len * 0.03))
    return warn_limit, fail_limit


def _assess_fidelity(input_text, output_text):
    output_norm = _normalize_text_for_fidelity(output_text)
    if not output_norm.strip():
        return "fail", "empty_output", {}

    src = _content_only(input_text)
    dst = _content_only(output_text)
    content_len = len(src)
    edits = _content_edit_distance(src, dst)
    warn_limit, fail_limit = _fidelity_thresholds(content_len)
    metrics = {
        "content_len": content_len,
        "content_edits": edits,
        "warn_limit": warn_limit,
        "fail_limit": fail_limit,
    }

    if edits <= warn_limit:
        return "pass", None, metrics
    if edits >= fail_limit:
        return "fail", f"low_fidelity(content_edits={edits}, fail_limit={fail_limit})", metrics
    return "warn", f"low_fidelity_warn(content_edits={edits}, warn_limit={warn_limit})", metrics


def call_ollama_segmentation(
    text,
    model="gemma3:12b-it-qat",
    ollama_url="http://localhost:11434",
    prompt_style="medium",
    save_input=None,
    save_raw=None,
    llm_device="cpu",
):
    """Calls Ollama for semantic segmentation of transcribed text."""
    template = PROMPTS.get(prompt_style, PROMPTS["medium"])
    prompt = template.format(text=text)
    if save_input:
        with open(save_input, "a", encoding="utf-8") as f:
            f.write(f"\n--- CHUNK ---\n{prompt}")

    max_retries = 2  # total attempts: 3
    base_backoff = 0.8
    max_timeout_sec = 600  # 10 minutes

    options = {
        "temperature": 0.0,
        "num_ctx": 4096,  # Increase context window if needed
    }
    # Let Ollama auto-select full GPU offload in GPU mode.
    if llm_device == "cpu":
        options["num_gpu"] = 0

    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                f"{ollama_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    "keep_alive": "10m",
                    "options": options,
                },
                timeout=max_timeout_sec
            )
            if response.status_code != 200:
                # Retry only transient HTTP errors
                if response.status_code in {408, 429} or response.status_code >= 500:
                    raise requests.exceptions.HTTPError(
                        f"transient_http_{response.status_code}: {response.text}"
                    )
                logger.error(
                    f"[LLM] Ollama HTTP error status={response.status_code}: "
                    f"{response.text}"
                )
                response.raise_for_status()
            
            res_json = response.json()
            if save_raw:
                with open(save_raw, "a", encoding="utf-8") as f:
                    f.write(f"\n--- CHUNK ---\n{json.dumps(res_json, ensure_ascii=False, indent=2)}")

            raw_text = res_json.get("response", "").strip()

            fidelity_status, reason, metrics = _assess_fidelity(text, raw_text)
            if fidelity_status == "fail":
                raise ValueError(f"quality_check_failed:{reason}")
            if fidelity_status == "warn":
                logger.warning(
                    "[LLM] Fidelity borderline "
                    f"({reason}; content_len={metrics['content_len']}, content_edits={metrics['content_edits']}). "
                    "continuing with mapping checks",
                )
            
            lines = [line.strip() for line in raw_text.split("\n") if line.strip()]
            if not lines:
                raise ValueError("quality_check_failed:empty_lines")

            return lines
        except requests.exceptions.ConnectionError as e:
            err = f"connection_error: {e}"
        except requests.exceptions.Timeout as e:
            err = f"timeout_error: {e}"
        except (requests.exceptions.HTTPError, ValueError) as e:
            err = str(e)
        except Exception as e:
            err = f"unknown_error: {e}"

        if attempt >= max_retries:
            if "connection_error" in err:
                logger.error("[LLM] Ollama server appears offline; start the server and retry")
            logger.error(f"[LLM] Request failed after retries: {err}")
            return None

        delay = base_backoff * (2 ** attempt) + random.uniform(0, 0.4)
        logger.warning(
            f"[LLM] Retry {attempt + 1}/{max_retries} in {delay:.2f}s ({err})",
        )
        time.sleep(delay)

def unload_model(model="gemma3:12b-it-qat", ollama_url="http://localhost:11434"):
    """Unloads the model from VRAM/RAM immediately."""
    try:
        requests.post(
            f"{ollama_url}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=5
        )
        logger.info(f"[LLM] Unloaded model from memory: {model}")
    except Exception as e:
        logger.warning(f"[LLM] Failed to unload model ({e})")
