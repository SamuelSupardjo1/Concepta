"""
src/utils/text_sanitizer.py
===========================
Text and Markdown sanitization utilities for Concepta.
Isolates HTML/CSS/JS code from leaking into Streamlit DOM,
and auto-fences educational code snippets into syntax-highlighted markdown blocks.
"""

import re
import html


def sanitize_chat_markdown(text: str) -> str:
    """
    Sanitize and safe-format chat markdown content for Concepta:
    1. Preserves existing markdown code blocks (```...```).
    2. Groups and fences unfenced multiline HTML/CSS blocks into ```html ... ``` code blocks.
    3. Merges consecutive code blocks into a single coherent block.
    4. Converts lone inline HTML tags (like `<style>`, `<p>`, `<h1>`) in text into backticks (`<style>`).
    5. Neutralizes any stray executable `<style>` or `<script>` tags so they cannot inject CSS/JS into the DOM.
    """
    if not text:
        return ""

    # Split by existing fenced code blocks (``` ... ```)
    tokens = re.split(r"(```[a-zA-Z0-9_\-]*\n[\s\S]*?```|```[\s\S]*?```)", text)
    processed_tokens = []

    for i, token in enumerate(tokens):
        # Odd indices are existing code blocks: keep verbatim
        if i % 2 == 1:
            processed_tokens.append(token)
            continue

        chunk = token
        paragraphs = re.split(r"\n\s*\n", chunk)
        new_paragraphs = []

        for para in paragraphs:
            para_stripped = para.strip()
            if not para_stripped:
                new_paragraphs.append(para)
                continue

            lines = [l.strip() for l in para_stripped.splitlines() if l.strip()]
            tag_lines = [
                l for l in lines
                if re.match(r"^<(?:!DOCTYPE|[a-zA-Z0-9_\-]+)[^>]*>|<\/[a-zA-Z0-9_\-]+>$", l)
                or re.match(r"^[.#]?[a-zA-Z0-9_\-\*\[\]\"'=:]+\s*\{\s*|\s*[a-zA-Z\-]+\s*:[^;]+;|\s*\}", l)
                or (l.startswith("<") and l.endswith(">"))
            ]

            is_full_code_block = (
                len(lines) > 0 and (
                    (len(tag_lines) >= 2 and len(tag_lines) >= len(lines) * 0.6)
                    or (lines[0].startswith("<head>") or lines[0].startswith("<style>") or lines[0].startswith("<html>") or lines[0].startswith("<!DOCTYPE"))
                )
            )

            if is_full_code_block:
                lang = "css" if ("{" in para_stripped and ":" in para_stripped and not "<" in para_stripped) else "html"
                new_paragraphs.append(f"```{lang}\n{para_stripped}\n```")
            else:
                if re.match(r"^<([a-zA-Z0-9_\-]+)[^>]*>.*<\/\1>$", para_stripped):
                    new_paragraphs.append(f"```html\n{para_stripped}\n```")
                    continue

                safe_para = re.sub(
                    r"(?<!`)(<\/?(?:style|script|head|body|html|meta|link|iframe|p|div|span|h[1-6]|table|tr|td|th|ul|ol|li|button|input|form|a|img|svg)[^>]*>)(?!`)",
                    r"`\1`",
                    para,
                    flags=re.IGNORECASE,
                )

                safe_para = re.sub(r"(?<!`)<style\b", r"`<style>`", safe_para, flags=re.IGNORECASE)
                safe_para = re.sub(r"(?<!`)</style>", r"`</style>`", safe_para, flags=re.IGNORECASE)
                safe_para = re.sub(r"(?<!`)<script\b", r"`<script>`", safe_para, flags=re.IGNORECASE)
                safe_para = re.sub(r"(?<!`)</script>", r"`</script>`", safe_para, flags=re.IGNORECASE)

                new_paragraphs.append(safe_para)

        merged_chunk = "\n\n".join(new_paragraphs)

        # Merge consecutive identical language code blocks
        merged_chunk = re.sub(
            r"```([a-zA-Z0-9_\-]*)\n([\s\S]*?)\n```\s*\n+```\1\n([\s\S]*?)\n```",
            r"```\1\n\2\n\n\3\n```",
            merged_chunk,
        )

        processed_tokens.append(merged_chunk)

    return "".join(processed_tokens)
