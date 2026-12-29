#!/usr/bin/env python3
"""
AnonPDF: in-place PDF text anonymization without rasterization.

This CLI rewrites PDF content streams and replaces matching text with same-length
characters. It preserves vector graphics and layout by modifying text operands
inside page content streams and Form XObjects.

Usage:
  python anon_pdf.py <INPUT> [--output <FILE>] [<verbatim words...>] [--regex <patterns...>]

Replacement behavior:
  - fixed: repeat a single character, e.g. "Zürich" -> "xxxxxx"

Notes:
  - Matches are applied to decoded text (via /ToUnicode or font encodings).
  - Regex replacements are applied after verbatim word replacements.
  - Matches cross adjacent text operands by default.
"""
import argparse
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import List, Tuple
try:
    from pypdf import PdfReader, PdfWriter
    from pypdf._cmap import get_encoding
    from pypdf.errors import PdfReadError
    from pypdf.generic import (
        ContentStream,
        EncodedStreamObject,
        NameObject,
        TextStringObject,
        ByteStringObject,
        IndirectObject,
    )
except ModuleNotFoundError as exc:
    if exc.name != "pypdf":
        raise
    requirements_path = Path(__file__).resolve().with_name("requirements.txt")
    requirements_hint = (
        f"  python -m pip install -r {requirements_path}"
        if requirements_path.exists()
        else "  python -m pip install -r /path/to/requirements.txt"
    )
    print(
        "Missing Python dependency: pypdf\n"
        "Install it with:\n"
        f"{requirements_hint}\n"
        "or:\n"
        "  python -m pip install 'pypdf>=5,<7'",
        file=sys.stderr,
    )
    sys.exit(2)

DEFAULT_REGEX_FLAGS = "iu"
DEFAULT_UNICODE_NORMALIZE = "NFD"
DEFAULT_NORMALIZE_WHITESPACE = True
DEFAULT_MATCH_ACROSS_OPERATORS = True
DEFAULT_MATCH_JOINER = "space"
DEFAULT_REPLACEMENT_MODE = "fixed"
DEFAULT_REPLACEMENT_CHAR = "x"
DEFAULT_REPLACEMENT_FALLBACKS = ["x", "#", "*", "-", "."]


def _replacement_for_match(match_text: str, mode: str, fixed_char: str) -> str:
    if not match_text:
        return ""
    if mode == "first-letter":
        repl_char = match_text[0]
    else:
        repl_char = fixed_char
    return repl_char * len(match_text)


def _regex_flags_from_string(flag_string: str) -> int:
    flags = 0
    for ch in flag_string:
        if ch == "i":
            flags |= re.IGNORECASE
        elif ch == "m":
            flags |= re.MULTILINE
        elif ch == "s":
            flags |= re.DOTALL
        elif ch == "u":
            flags |= re.UNICODE
    return flags


def _validate_regexes(regexes: List[str], regex_flags: int) -> None:
    for needle in regexes:
        if not needle:
            continue
        try:
            re.compile(needle, flags=regex_flags)
        except re.error as exc:
            raise ValueError(f'Invalid regex "{needle}": {exc}') from exc


def _normalize_regex_whitespace(pattern: str) -> str:
    out = []
    in_class = False
    escaped = False
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\":
            out.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "[":
            in_class = True
            out.append(ch)
            i += 1
            continue
        if ch == "]" and in_class:
            in_class = False
            out.append(ch)
            i += 1
            continue
        if not in_class and ch in " \t\n\r\f\v":
            while i + 1 < len(pattern) and pattern[i + 1] in " \t\n\r\f\v":
                i += 1
            out.append(r"\s+")
            i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _replace_all(
    text: str,
    words: List[str],
    regexes: List[str],
    regex_flags: int,
    replace_mode: str,
    replace_char: str,
    unicode_normalize: str,
    normalize_whitespace: bool,
) -> tuple[str, List[int], List[int]]:
    if unicode_normalize != "none":
        text = unicodedata.normalize(unicode_normalize, text)
    result = text
    word_counts = [0] * len(words)
    regex_counts = [0] * len(regexes)
    for idx_word, needle in enumerate(words):
        if not needle:
            continue
        if normalize_whitespace and re.search(r"\s", needle):
            escaped = re.escape(needle)
            whitespace_pattern = re.sub(r"(?:\\ |\\t|\\n|\\r|\\f|\\v)+", r"\\s+", escaped)
            pattern = re.compile(whitespace_pattern, flags=regex_flags)
            result, n = pattern.subn(
                lambda m: _replacement_for_match(m.group(0), replace_mode, replace_char),
                result,
            )
            word_counts[idx_word] += n
        else:
            start = 0
            while True:
                idx = result.find(needle, start)
                if idx == -1:
                    break
                repl = _replacement_for_match(needle, replace_mode, replace_char)
                result = result[:idx] + repl + result[idx + len(needle) :]
                start = idx + len(repl)
                word_counts[idx_word] += 1
    for idx_re, needle in enumerate(regexes):
        if not needle:
            continue
        if normalize_whitespace:
            needle = _normalize_regex_whitespace(needle)
        pattern = re.compile(needle, flags=regex_flags)
        result, n = pattern.subn(
            lambda m: _replacement_for_match(m.group(0), replace_mode, replace_char),
            result,
        )
        regex_counts[idx_re] += n
    return result, word_counts, regex_counts


def _normalize_with_mapping(text: str, form: str) -> tuple[str, list[int]]:
    if form == "none":
        return text, list(range(len(text)))
    out_chars: list[str] = []
    mapping: list[int] = []
    for idx, ch in enumerate(text):
        normalized = unicodedata.normalize(form, ch)
        for n_ch in normalized:
            out_chars.append(n_ch)
            mapping.append(idx)
    return "".join(out_chars), mapping


def _replace_all_with_mapping(
    text: str,
    words: List[str],
    regexes: List[str],
    regex_flags: int,
    replace_mode: str,
    replace_char: str,
    unicode_normalize: str,
    normalize_whitespace: bool,
) -> tuple[str, List[int], List[int]]:
    if unicode_normalize == "none":
        return _replace_all(
            text,
            words,
            regexes,
            regex_flags,
            replace_mode,
            replace_char,
            unicode_normalize,
            normalize_whitespace,
        )
    normalized_text, norm_to_orig = _normalize_with_mapping(text, unicode_normalize)
    norm_chars = list(normalized_text)
    orig_chars = list(text)
    word_counts = [0] * len(words)
    regex_counts = [0] * len(regexes)

    def apply_match(start: int, end: int, match_text_norm: str) -> None:
        if start >= end:
            return
        orig_start = norm_to_orig[start]
        orig_end = norm_to_orig[end - 1] + 1
        orig_slice = "".join(orig_chars[orig_start:orig_end])
        repl_orig = _replacement_for_match(orig_slice, replace_mode, replace_char)
        orig_chars[orig_start:orig_end] = list(repl_orig)
        repl_norm = _replacement_for_match(match_text_norm, replace_mode, replace_char)
        norm_chars[start:end] = list(repl_norm)

    # Word replacements
    for idx_word, needle in enumerate(words):
        if not needle:
            continue
        if normalize_whitespace and re.search(r"\s", needle):
            escaped = re.escape(needle)
            whitespace_pattern = re.sub(r"(?:\\ |\\t|\\n|\\r|\\f|\\v)+", r"\\s+", escaped)
            pattern = re.compile(whitespace_pattern, flags=regex_flags)
            matches = list(pattern.finditer("".join(norm_chars)))
            for match in matches:
                apply_match(match.start(), match.end(), match.group(0))
            word_counts[idx_word] += len(matches)
        else:
            start = 0
            haystack = "".join(norm_chars)
            while True:
                idx = haystack.find(needle, start)
                if idx == -1:
                    break
                apply_match(idx, idx + len(needle), haystack[idx : idx + len(needle)])
                word_counts[idx_word] += 1
                haystack = "".join(norm_chars)
                start = idx + len(needle)

    # Regex replacements
    for idx_re, needle in enumerate(regexes):
        if not needle:
            continue
        if normalize_whitespace:
            needle = _normalize_regex_whitespace(needle)
        pattern = re.compile(needle, flags=regex_flags)
        matches = list(pattern.finditer("".join(norm_chars)))
        for match in matches:
            apply_match(match.start(), match.end(), match.group(0))
        regex_counts[idx_re] += len(matches)

    return "".join(orig_chars), word_counts, regex_counts


def _replace_in_text_operand(
    operand,
    words: List[str],
    regexes: List[str],
    regex_flags: int,
    replace_mode: str,
    replace_char: str,
    unicode_normalize: str,
    normalize_whitespace: bool,
):
    if isinstance(operand, TextStringObject):
        text = str(operand)
        replaced, w_counts, r_counts = _replace_all(
            text,
            words,
            regexes,
            regex_flags,
            replace_mode,
            replace_char,
            unicode_normalize,
            normalize_whitespace,
        )
        if replaced != text:
            return TextStringObject(replaced), w_counts, r_counts
        return operand, [0] * len(words), [0] * len(regexes)
    if isinstance(operand, ByteStringObject):
        # Best-effort for byte strings: try latin-1 to preserve byte length.
        data = bytes(operand)
        try:
            text = data.decode("latin-1")
        except Exception:
            return operand, [0] * len(words), [0] * len(regexes)
        replaced, w_counts, r_counts = _replace_all(
            text,
            words,
            regexes,
            regex_flags,
            replace_mode,
            replace_char,
            unicode_normalize,
            normalize_whitespace,
        )
        if replaced != text:
            return ByteStringObject(replaced.encode("latin-1")), w_counts, r_counts
        return operand, [0] * len(words), [0] * len(regexes)
    return operand, [0] * len(words), [0] * len(regexes)


def _decode_text_bytes(raw: bytes, font_encoding, font_map: dict) -> str:
    if font_map:
        bytes_per_char = font_map.get(-1, 1)
        out = []
        for i in range(0, len(raw), bytes_per_char):
            chunk = raw[i : i + bytes_per_char]
            if bytes_per_char == 1:
                key = chunk.decode("charmap", "surrogatepass")
            else:
                key = chunk.decode("utf-16-be", "surrogatepass")
            out.append(font_map.get(key, key))
        return "".join(out)
    if isinstance(font_encoding, dict):
        return "".join(font_encoding.get(b, "�") for b in raw)
    if isinstance(font_encoding, str):
        return raw.decode(font_encoding, "surrogatepass")
    return raw.decode("latin-1", "surrogatepass")


def _text_string_original_bytes(item: TextStringObject) -> bytes:
    try:
        return bytes(item.original_bytes)
    except Exception:
        try:
            return bytes(item.get_encoded_bytes())
        except Exception:
            return str(item).encode("latin-1", "surrogatepass")


def _build_font_maps(font_resource) -> tuple[object, dict, dict[str, bytes]]:
    font_resource = font_resource.get_object() if isinstance(font_resource, IndirectObject) else font_resource
    font_encoding, font_map = get_encoding(font_resource)
    # Keep pypdf's -1 entry so _decode_text_bytes reads the full character code.
    font_glyph_byte_map: dict[str, bytes] = {}
    if isinstance(font_encoding, str):
        for key, value in font_map.items():
            if not isinstance(value, str):
                continue
            try:
                font_glyph_byte_map[value] = key.encode(font_encoding)
            except Exception:
                pass
    else:
        for k, v in font_encoding.items():
            font_glyph_byte_map[v] = bytes((k,))
        font_encoding_rev = {v: bytes((k,)) for k, v in font_encoding.items()}
        for key, value in font_map.items():
            if not isinstance(value, str):
                continue
            if isinstance(key, str):
                font_glyph_byte_map[value] = font_encoding_rev.get(key, key.encode("latin-1", "ignore"))
    return font_encoding, font_map, font_glyph_byte_map


def _compute_fallback_bytes(
    font_glyph_byte_map: dict[str, bytes], replacement_fallbacks: List[str] | None
) -> list[bytes]:
    if not font_glyph_byte_map:
        return []
    if replacement_fallbacks:
        for ch in replacement_fallbacks:
            if ch in font_glyph_byte_map:
                return [font_glyph_byte_map[ch]]
    for ch, b in font_glyph_byte_map.items():
        if not ch.isspace():
            return [b]
    return [next(iter(font_glyph_byte_map.values()))]


def _encode_unicode(
    text: str,
    font_encoding,
    font_glyph_byte_map: dict[str, bytes],
    replacement_fallbacks: List[str] | None = None,
    replacement_fallback_bytes: list[bytes] | None = None,
) -> bytes:
    if isinstance(font_encoding, dict):
        rev = {v: bytes((k,)) for k, v in font_encoding.items()}
    else:
        rev = {}
    out = []
    fallback_bytes: list[bytes] = []
    if replacement_fallback_bytes:
        fallback_bytes.extend(replacement_fallback_bytes)
    if replacement_fallbacks:
        for ch in replacement_fallbacks:
            if ch in font_glyph_byte_map:
                fallback_bytes.append(font_glyph_byte_map[ch])
                break
    for ch in text:
        if ch in font_glyph_byte_map:
            out.append(font_glyph_byte_map[ch])
        elif isinstance(font_encoding, str):
            if fallback_bytes and ch not in font_glyph_byte_map:
                out.append(fallback_bytes[0])
            else:
                encoded = ch.encode(font_encoding, "replace")
                if encoded == b"?" and fallback_bytes:
                    out.append(fallback_bytes[0])
                else:
                    out.append(encoded)
        elif isinstance(font_encoding, dict):
            out.append(rev.get(ch, fallback_bytes[0] if fallback_bytes else b"?"))
        else:
            if fallback_bytes and ch not in font_glyph_byte_map:
                out.append(fallback_bytes[0])
            else:
                encoded = ch.encode("latin-1", "replace")
                if encoded == b"?" and fallback_bytes:
                    out.append(fallback_bytes[0])
                else:
                    out.append(encoded)
    return b"".join(out)


def _process_content_stream(
    stream_obj,
    reader,
    words: List[str],
    regexes: List[str],
    resources,
    regex_flags: int,
    replace_mode: str,
    replace_char: str,
    match_across_operators: bool = False,
    match_joiner: str = "space",
    unicode_normalize: str = "none",
    normalize_whitespace: bool = True,
    replacement_fallbacks: List[str] | None = None,
    dry_run: bool = False,
) -> tuple[ContentStream, List[int], List[int]]:
    content = ContentStream(stream_obj, reader)
    new_ops = []
    word_counts = [0] * len(words)
    regex_counts = [0] * len(regexes)
    current_font = None
    font_cache: dict[str, tuple[object, dict, dict[str, bytes], list[bytes]]] = {}
    if match_joiner == "space":
        joiner = " "
    else:
        joiner = ""

    def decode_item(item) -> tuple[str, callable] | None:
        if current_font and resources:
            font_dict = resources.get("/Font", {})
            font_res = font_dict.get(current_font)
            if font_res:
                if current_font not in font_cache:
                    font_encoding, font_map, font_glyph_byte_map = _build_font_maps(font_res)
                    fallback_bytes = _compute_fallback_bytes(
                        font_glyph_byte_map, replacement_fallbacks
                    )
                    font_cache[current_font] = (
                        font_encoding,
                        font_map,
                        font_glyph_byte_map,
                        fallback_bytes,
                    )
                font_encoding, font_map, font_glyph_byte_map, fallback_bytes = font_cache[
                    current_font
                ]
                if isinstance(item, TextStringObject):
                    raw = _text_string_original_bytes(item)
                elif isinstance(item, ByteStringObject):
                    raw = bytes(item)
                else:
                    return None
                decoded = _decode_text_bytes(raw, font_encoding, font_map)
                def encoder(new_text: str):
                    new_raw = _encode_unicode(
                        new_text,
                        font_encoding,
                        font_glyph_byte_map,
                        replacement_fallbacks,
                        fallback_bytes,
                    )
                    return ByteStringObject(new_raw)

                return decoded, encoder
        if isinstance(item, TextStringObject):
            return str(item), lambda s: TextStringObject(s)
        if isinstance(item, ByteStringObject):
            try:
                text = bytes(item).decode("latin-1")
            except Exception:
                return None
            return text, lambda s: ByteStringObject(s.encode("latin-1"))
        return None

    if match_across_operators:
        segments: list[dict] = []
        segment_runs: list[int] = []
        run_id = 0
        # Treat large negative TJ spacing adjustments (extra spacing) as word breaks.
        tj_space_threshold = -250
        text_related_ops = {
            "BT",
            "ET",
            "Tf",
            "Tm",
            "Td",
            "TD",
            "T*",
            "Tc",
            "Tw",
            "Tz",
            "TL",
            "Ts",
            "Tr",
            "Tj",
            "TJ",
            "'",
            '"',
        }
        last_font = None
        for operands, operator in content.operations:
            op = operator.decode("utf-8") if isinstance(operator, bytes) else operator
            if op == "BT" or op == "ET":
                # Keep grouping across text objects; only reset font tracking.
                last_font = None
            if op == "Tf" and operands:
                current_font = str(operands[0])
            if op in ("Tj", "'", '"'):
                if operands:
                    decoded = decode_item(operands[0])
                    if decoded:
                        text, encoder = decoded
                        segments.append(
                            {
                                "text": text,
                                "set": lambda s, ops=operands, enc=encoder: ops.__setitem__(0, enc(s)),
                                "font": current_font,
                                "gap_after": False,
                            }
                        )
                        if last_font is not None and current_font != last_font:
                            run_id += 1
                        segment_runs.append(run_id)
                        last_font = current_font
            elif op == "TJ":
                if operands and hasattr(operands[0], "__iter__"):
                    arr = operands[0]
                    last_seg_index: int | None = None
                    for idx, item in enumerate(arr):
                        if isinstance(item, (int, float)):
                            if last_seg_index is not None and item <= tj_space_threshold:
                                segments[last_seg_index]["gap_after"] = True
                            continue
                        decoded = decode_item(item)
                        if decoded:
                            text, encoder = decoded
                            segments.append(
                                {
                                    "text": text,
                                    "set": lambda s, a=arr, i=idx, enc=encoder: a.__setitem__(i, enc(s)),
                                    "font": current_font,
                                    "gap_after": False,
                                }
                            )
                            last_seg_index = len(segments) - 1
                            if last_font is not None and current_font != last_font:
                                run_id += 1
                            segment_runs.append(run_id)
                            last_font = current_font
            new_ops.append((operands, operator))

        # Run replacements across segments, grouped by run_id.
        for run in sorted(set(segment_runs)):
            run_indices = [i for i, r in enumerate(segment_runs) if r == run]
            if not run_indices:
                continue
            run_segments = [segments[i] for i in run_indices if segments[i]["text"]]
            if not run_segments:
                continue
            virtual_chars: list[str] = []
            mapping: list[tuple[int, int] | None] = []
            for si, seg in enumerate(run_segments):
                for ci, ch in enumerate(seg["text"]):
                    virtual_chars.append(ch)
                    mapping.append((si, ci))
                if joiner and si != len(run_segments) - 1:
                    next_seg = run_segments[si + 1]["text"]
                    # Avoid inserting a joiner around combining diacritics split into their own segment.
                    if seg["text"] and "\u0300" <= seg["text"][-1] <= "\u036f":
                        continue
                    if next_seg and any("\u0300" <= ch <= "\u036f" for ch in next_seg):
                        continue
                    # Insert a joiner only when there's an explicit spacing gap.
                    if seg.get("gap_after") and seg["text"] and not seg["text"][-1].isspace():
                        if not next_seg or not next_seg[:1].isspace():
                            virtual_chars.append(joiner)
                            mapping.append(None)
            virtual_text = "".join(virtual_chars)
            replaced, w_counts, r_counts = _replace_all_with_mapping(
                virtual_text,
                words,
                regexes,
                regex_flags,
                replace_mode,
                replace_char,
                unicode_normalize,
                normalize_whitespace,
            )
            if replaced == virtual_text:
                continue
            word_counts = [a + b for a, b in zip(word_counts, w_counts)]
            regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
            if not dry_run:
                seg_chars = [list(seg["text"]) for seg in run_segments]
                changed = set()
                for idx, map_entry in enumerate(mapping):
                    if map_entry is None:
                        continue
                    si, ci = map_entry
                    new_ch = replaced[idx]
                    if seg_chars[si][ci] != new_ch:
                        seg_chars[si][ci] = new_ch
                        changed.add(si)
                for si in changed:
                    run_segments[si]["set"]("".join(seg_chars[si]))
                    run_segments[si]["text"] = "".join(seg_chars[si])
        content.operations = new_ops
        # Force serialization from operations.
        content._data = b""
        content._decoded_data = None
        content._encoded_data = None
        content._compress = None
        content._filters = None
        content._constants = None
        content._resolved_objects = None
        content._is_inline_image = False
        return content, word_counts, regex_counts
    for operands, operator in content.operations:
        op = operator.decode("utf-8") if isinstance(operator, bytes) else operator
        if op == "Tf" and operands:
            current_font = str(operands[0])
        if op in ("Tj", "'", '"'):
            if operands:
                if current_font and resources:
                    font_dict = resources.get("/Font", {})
                    font_res = font_dict.get(current_font)
                    if font_res:
                        if current_font not in font_cache:
                            font_encoding, font_map, font_glyph_byte_map = _build_font_maps(font_res)
                            fallback_bytes = _compute_fallback_bytes(
                                font_glyph_byte_map, replacement_fallbacks
                            )
                            font_cache[current_font] = (
                                font_encoding,
                                font_map,
                                font_glyph_byte_map,
                                fallback_bytes,
                            )
                        (
                            font_encoding,
                            font_map,
                            font_glyph_byte_map,
                            fallback_bytes,
                        ) = font_cache[current_font]
                        if isinstance(operands[0], TextStringObject):
                            raw = _text_string_original_bytes(operands[0])
                        elif isinstance(operands[0], ByteStringObject):
                            raw = bytes(operands[0])
                        else:
                            raw = None
                        if raw is not None:
                            decoded = _decode_text_bytes(raw, font_encoding, font_map)
                            replaced, w_counts, r_counts = _replace_all(
                                decoded,
                                words,
                                regexes,
                                regex_flags,
                                replace_mode,
                                replace_char,
                                unicode_normalize,
                                normalize_whitespace,
                            )
                            if replaced != decoded:
                                new_raw = _encode_unicode(
                                    replaced,
                                    font_encoding,
                                    font_glyph_byte_map,
                                    replacement_fallbacks,
                                    fallback_bytes,
                                )
                                operands[0] = ByteStringObject(new_raw)
                                word_counts = [a + b for a, b in zip(word_counts, w_counts)]
                                regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
                        else:
                            new_val, w_counts, r_counts = _replace_in_text_operand(
                                operands[0],
                                words,
                                regexes,
                                regex_flags,
                                replace_mode,
                                replace_char,
                                unicode_normalize,
                                normalize_whitespace,
                            )
                            operands[0] = new_val
                            word_counts = [a + b for a, b in zip(word_counts, w_counts)]
                            regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
                    else:
                        new_val, w_counts, r_counts = _replace_in_text_operand(
                            operands[0],
                            words,
                            regexes,
                            regex_flags,
                            replace_mode,
                            replace_char,
                            unicode_normalize,
                            normalize_whitespace,
                        )
                        operands[0] = new_val
                        word_counts = [a + b for a, b in zip(word_counts, w_counts)]
                        regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
                else:
                    new_val, w_counts, r_counts = _replace_in_text_operand(
                        operands[0],
                        words,
                        regexes,
                        regex_flags,
                        replace_mode,
                        replace_char,
                        unicode_normalize,
                        normalize_whitespace,
                    )
                    operands[0] = new_val
                    word_counts = [a + b for a, b in zip(word_counts, w_counts)]
                    regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
        elif op == "TJ":
            if operands and hasattr(operands[0], "__iter__"):
                arr = operands[0]
                for idx, item in enumerate(arr):
                    if current_font and resources:
                        font_dict = resources.get("/Font", {})
                        font_res = font_dict.get(current_font)
                        if font_res:
                            if current_font not in font_cache:
                                font_encoding, font_map, font_glyph_byte_map = _build_font_maps(font_res)
                                fallback_bytes = _compute_fallback_bytes(
                                    font_glyph_byte_map, replacement_fallbacks
                                )
                                font_cache[current_font] = (
                                    font_encoding,
                                    font_map,
                                    font_glyph_byte_map,
                                    fallback_bytes,
                                )
                            (
                                font_encoding,
                                font_map,
                                font_glyph_byte_map,
                                fallback_bytes,
                            ) = font_cache[current_font]
                            if isinstance(item, TextStringObject):
                                raw = _text_string_original_bytes(item)
                            elif isinstance(item, ByteStringObject):
                                raw = bytes(item)
                            else:
                                raw = None
                            if raw is not None:
                                decoded = _decode_text_bytes(raw, font_encoding, font_map)
                                replaced, w_counts, r_counts = _replace_all(
                                    decoded,
                                    words,
                                    regexes,
                                    regex_flags,
                                    replace_mode,
                                    replace_char,
                                    unicode_normalize,
                                    normalize_whitespace,
                                )
                                if replaced != decoded:
                                    new_raw = _encode_unicode(
                                        replaced,
                                        font_encoding,
                                        font_glyph_byte_map,
                                        replacement_fallbacks,
                                        fallback_bytes,
                                    )
                                    arr[idx] = ByteStringObject(new_raw)
                                    word_counts = [a + b for a, b in zip(word_counts, w_counts)]
                                    regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
                                else:
                                    arr[idx] = item
                            else:
                                new_val, w_counts, r_counts = _replace_in_text_operand(
                                    item,
                                    words,
                                    regexes,
                                    regex_flags,
                                    replace_mode,
                                    replace_char,
                                    unicode_normalize,
                                    normalize_whitespace,
                                )
                                arr[idx] = new_val
                                word_counts = [a + b for a, b in zip(word_counts, w_counts)]
                                regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
                        else:
                            new_val, w_counts, r_counts = _replace_in_text_operand(
                                item,
                                words,
                                regexes,
                                regex_flags,
                                replace_mode,
                                replace_char,
                                unicode_normalize,
                                normalize_whitespace,
                            )
                            arr[idx] = new_val
                            word_counts = [a + b for a, b in zip(word_counts, w_counts)]
                            regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
                    else:
                        new_val, w_counts, r_counts = _replace_in_text_operand(
                            item,
                            words,
                            regexes,
                            regex_flags,
                            replace_mode,
                            replace_char,
                            unicode_normalize,
                            normalize_whitespace,
                        )
                        arr[idx] = new_val
                        word_counts = [a + b for a, b in zip(word_counts, w_counts)]
                        regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
        new_ops.append((operands, operator))
    content.operations = new_ops
    # Force serialization from operations.
    content._data = b""
    content._decoded_data = None
    content._encoded_data = None
    content._compress = None
    content._filters = None
    content._constants = None
    content._resolved_objects = None
    content._is_inline_image = False
    return content, word_counts, regex_counts


def _indirect_key(obj) -> Tuple[int, int] | None:
    if isinstance(obj, IndirectObject):
        return (obj.idnum, obj.generation)
    if hasattr(obj, "indirect_reference") and obj.indirect_reference is not None:
        ref = obj.indirect_reference
        return (ref.idnum, ref.generation)
    return None


def _process_xobjects(
    resources,
    reader,
    words: List[str],
    regexes: List[str],
    visited: set,
    dry_run: bool,
    parent_resources=None,
    regex_flags: int = 0,
    replace_mode: str = "fixed",
    replace_char: str = "x",
    match_across_operators: bool = False,
    match_joiner: str = "space",
    unicode_normalize: str = "none",
    normalize_whitespace: bool = True,
    replacement_fallbacks: List[str] | None = None,
) -> tuple[List[int], List[int]]:
    if resources is None:
        resources = parent_resources
    if resources is None:
        return [0] * len(words), [0] * len(regexes)
    if isinstance(resources, IndirectObject):
        resources = resources.get_object()
    xobjs = resources.get("/XObject")
    if xobjs is None:
        return [0] * len(words), [0] * len(regexes)
    if isinstance(xobjs, IndirectObject):
        xobjs = xobjs.get_object()
    word_counts = [0] * len(words)
    regex_counts = [0] * len(regexes)
    for _, xobj_ref in xobjs.items():
        xobj = xobj_ref
        if isinstance(xobj_ref, IndirectObject):
            key = _indirect_key(xobj_ref)
            if key and key in visited:
                continue
            if key:
                visited.add(key)
            xobj = xobj_ref.get_object()
        subtype = xobj.get("/Subtype")
        if subtype == "/Form":
            # Process the form XObject's content stream (the XObject itself is a stream).
            content, w_counts, r_counts = _process_content_stream(
                xobj,
                reader,
                words,
                regexes,
                xobj.get("/Resources") or resources,
                regex_flags,
                replace_mode,
                replace_char,
                match_across_operators,
                match_joiner,
                unicode_normalize,
                normalize_whitespace,
                replacement_fallbacks,
                dry_run=dry_run,
            )
            if not dry_run and (any(w_counts) or any(r_counts)):
                # ContentStream has decoded the original filter chain. pypdf can
                # re-encode via Flate while preserving the shared Form object.
                if isinstance(xobj, EncodedStreamObject):
                    xobj[NameObject("/Filter")] = NameObject("/FlateDecode")
                    xobj.pop("/DecodeParms", None)
                xobj.set_data(content.get_data())
            word_counts = [a + b for a, b in zip(word_counts, w_counts)]
            regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
            # Recurse into nested resources.
            w_counts, r_counts = _process_xobjects(
                xobj.get("/Resources"),
                reader,
                words,
                regexes,
                visited,
                dry_run,
                parent_resources=resources,
                regex_flags=regex_flags,
                replace_mode=replace_mode,
                replace_char=replace_char,
                match_across_operators=match_across_operators,
                match_joiner=match_joiner,
                unicode_normalize=unicode_normalize,
                normalize_whitespace=normalize_whitespace,
                replacement_fallbacks=replacement_fallbacks,
            )
            word_counts = [a + b for a, b in zip(word_counts, w_counts)]
            regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
    return word_counts, regex_counts


def anonymize_pdf(
    input_path: str,
    output_path: str,
    words: List[str],
    regexes: List[str],
    regex_flags: int,
    dry_run: bool,
    replace_mode: str,
    replace_char: str,
    match_across_operators: bool = False,
    match_joiner: str = "space",
    unicode_normalize: str = "none",
    normalize_whitespace: bool = True,
    replacement_fallbacks: List[str] | None = None,
) -> tuple[List[int], List[int]]:
    reader = PdfReader(input_path)
    if not dry_run:
        _warn_hidden_content(reader)
    visited = set()
    word_counts = [0] * len(words)
    regex_counts = [0] * len(regexes)

    for base_page in reader.pages:
        # Page content stream
        content, w_counts, r_counts = _process_content_stream(
            base_page.get("/Contents"),
            reader,
            words,
            regexes,
            base_page.get("/Resources"),
            regex_flags,
            replace_mode,
            replace_char,
            match_across_operators,
            match_joiner,
            unicode_normalize,
            normalize_whitespace,
            replacement_fallbacks,
            dry_run=dry_run,
        )
        if not dry_run and (any(w_counts) or any(r_counts)):
            base_page[NameObject("/Contents")] = content
        word_counts = [a + b for a, b in zip(word_counts, w_counts)]
        regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]
        # XObject form streams (common for text)
        w_counts, r_counts = _process_xobjects(
            base_page.get("/Resources"),
            reader,
            words,
            regexes,
            visited=visited,
            dry_run=dry_run,
            regex_flags=regex_flags,
            replace_mode=replace_mode,
            replace_char=replace_char,
            match_across_operators=match_across_operators,
            match_joiner=match_joiner,
            unicode_normalize=unicode_normalize,
            normalize_whitespace=normalize_whitespace,
            replacement_fallbacks=replacement_fallbacks,
        )
        word_counts = [a + b for a, b in zip(word_counts, w_counts)]
        regex_counts = [a + b for a, b in zip(regex_counts, r_counts)]

    if not dry_run:
        writer = PdfWriter()
        for page in reader.pages:
            writer.add_page(page)
        if os.path.abspath(output_path) == os.path.abspath(input_path):
            out_dir = os.path.dirname(os.path.abspath(output_path))
            with tempfile.NamedTemporaryFile(delete=False, dir=out_dir, suffix=".pdf") as tmp:
                writer.write(tmp)
                temp_path = tmp.name
            os.replace(temp_path, output_path)
        else:
            with open(output_path, "wb") as f:
                writer.write(f)
    return word_counts, regex_counts


def _resolve_pdf_object(obj):
    try:
        return obj.get_object()
    except Exception:
        return obj


def _resolve_nested(obj, _seen=None):
    if _seen is None:
        _seen = set()
    obj = _resolve_pdf_object(obj)
    obj_id = id(obj)
    if obj_id in _seen:
        return "<circular>"
    _seen.add(obj_id)
    if isinstance(obj, dict):
        resolved = {}
        for k, v in obj.items():
            resolved[k] = _resolve_nested(v, _seen)
        return resolved
    if isinstance(obj, list):
        return [_resolve_nested(v, _seen) for v in obj]
    return obj


def _strip_name_value_entries(obj):
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            v = _strip_name_value_entries(v)
            if isinstance(v, str) and v.startswith("/"):
                continue
            cleaned[k] = v
        return cleaned
    if isinstance(obj, list):
        return [_strip_name_value_entries(v) for v in obj]
    return obj


def _summarize_value(value, limit: int = 80) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + "...(truncated)"


_ANNOT_SENSITIVE_KEYS = {
    "/Contents",
    "/Subj",
    "/T",
    "/RC",
}


def _extract_sensitive_annotation_fields(annot_dict):
    result = {}
    for key, value in annot_dict.items():
        if key in _ANNOT_SENSITIVE_KEYS:
            if key == "/RC":
                result[key] = _extract_rc_text(value)
            else:
                result[key] = value
    return result


def _extract_rc_text(value):
    text = str(value or "")
    if not text:
        return text
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or str(value)


def _collect_stream_types(reader: PdfReader) -> dict[str, int]:
    types: dict[str, int] = {}
    seen = set()

    def _walk(obj):
        obj = _resolve_pdf_object(obj)
        obj_id = id(obj)
        if obj_id in seen:
            return
        seen.add(obj_id)
        if isinstance(obj, dict):
            if "/Length" in obj:
                t = str(obj.get("/Type") or "/Stream")
                st = obj.get("/Subtype")
                key = f"{t} {st}" if st else t
                types[key] = types.get(key, 0) + 1
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(reader.trailer)
    return types


def _collect_names_from_nametree(node, names: list[str]) -> None:
    node = _resolve_pdf_object(node)
    if not isinstance(node, dict):
        return
    arr = node.get("/Names")
    if arr:
        arr = _resolve_pdf_object(arr)
        if isinstance(arr, list):
            for i in range(0, len(arr), 2):
                try:
                    names.append(str(arr[i]))
                except Exception:
                    continue
    kids = node.get("/Kids")
    if kids:
        kids = _resolve_pdf_object(kids)
        if isinstance(kids, list):
            for kid in kids:
                _collect_names_from_nametree(kid, names)


def _collect_acroform_fields(field, prefix: str, out: list[tuple[str, str | None]]) -> None:
    field = _resolve_pdf_object(field)
    if not isinstance(field, dict):
        return
    name_part = field.get("/T")
    name = prefix
    if name_part:
        name = f"{prefix}.{name_part}" if prefix else str(name_part)
    value = field.get("/V") or field.get("/DV")
    if name_part or value is not None:
        out.append((name or "<unnamed>", _summarize_value(value) if value is not None else None))
    kids = field.get("/Kids")
    if kids:
        kids = _resolve_pdf_object(kids)
        if isinstance(kids, list):
            for kid in kids:
                _collect_acroform_fields(kid, name, out)


def _warn_hidden_content(reader: PdfReader) -> None:
    warnings: List[str] = []
    extra_streams: List[str] = []
    trailer = reader.trailer
    info = _resolve_pdf_object(trailer.get("/Info"))
    if info:
        fields = []
        other_keys = 0
        for key in ("/Author", "/Producer", "/Title", "/Subject"):
            value = info.get(key)
            if str(value or "").strip():
                fields.append(f"{key}={_summarize_value(value)}")
        for key, value in info.items():
            if key in ("/Author", "/Producer", "/Title", "/Subject"):
                continue
            if str(value or "").strip():
                other_keys += 1
        if fields:
            suffix = f" (+{other_keys} other keys)" if other_keys else ""
            warnings.append("Document Info: " + ", ".join(fields) + suffix)
    if trailer.get("/Metadata"):
        warnings.append("XMP metadata stream present.")
        extra_streams.append("/Metadata (XMP)")
    root = _resolve_pdf_object(trailer.get("/Root"))
    if root:
        if root.get("/AcroForm"):
            warnings.append("AcroForm present (form values and appearances).")
            acro = _resolve_pdf_object(root.get("/AcroForm"))
            if isinstance(acro, dict) and acro.get("/XFA"):
                extra_streams.append("/AcroForm /XFA")
        names = _resolve_pdf_object(root.get("/Names"))
        if names and _resolve_pdf_object(names.get("/EmbeddedFiles")):
            embedded = _resolve_pdf_object(names.get("/EmbeddedFiles"))
            file_names: list[str] = []
            _collect_names_from_nametree(embedded, file_names)
            if file_names:
                file_names = sorted(set(file_names))
                warnings.append("Embedded files: " + ", ".join(file_names))
            else:
                warnings.append("Embedded files present.")
        if root.get("/StructTreeRoot"):
            warnings.append("Tagged PDF structure present (structure tree).")
    annots_count = 0
    annot_dumps: List[str] = []
    for page in reader.pages:
        annots = _resolve_pdf_object(page.get("/Annots"))
        if annots:
            try:
                annots_count += len(annots)
            except Exception:
                annots_count += 1
            for annot in annots:
                try:
                    a = _resolve_pdf_object(annot)
                except Exception:
                    continue
                try:
                    cleaned = dict(a)
                except Exception:
                    annot_dumps.append(str(a))
                    continue
                cleaned.pop("/Border", None)
                cleaned.pop("/Rect", None)
                cleaned = _strip_name_value_entries(cleaned)
                sensitive = _extract_sensitive_annotation_fields(cleaned)
                if sensitive:
                    for k, v in list(sensitive.items()):
                        if isinstance(v, dict):
                            sensitive[k] = {
                                sk: _summarize_value(sv) for sk, sv in v.items()
                            }
                        else:
                            sensitive[k] = _summarize_value(v)
                    annot_dumps.append(str(sensitive))
                else:
                    annot_dumps.append("{}")
    if annots_count:
        lines = [
            f"Annotations present ({annots_count}). Text may be in /AP or link actions."
        ]
        for idx, dump in enumerate(annot_dumps, start=1):
            lines.append(f"Annotation {idx}:")
            if dump == "{}":
                lines.append("  (no sensitive fields found)")
                continue
            if dump.startswith("{") and dump.endswith("}"):
                body = dump[1:-1].strip()
                if body:
                    for part in body.split(", "):
                        lines.append(f"  {part}")
                else:
                    lines.append("  (no sensitive fields found)")
            else:
                lines.append(f"  {dump}")
        warnings.append("\n".join(lines))
    if extra_streams:
        warnings.append("Other streams not processed: " + ", ".join(extra_streams))
    stream_types = _collect_stream_types(reader)
    if stream_types:
        handled = {
            "/Stream",
            "/XObject /Form",
        }
        extra = {k: v for k, v in stream_types.items() if k not in handled}
        if extra:
            lines = ["Other stream types detected:"]
            for key in sorted(extra.keys()):
                lines.append(f"  {key} ({extra[key]})")
            warnings.append("\n".join(lines))

    if warnings:
        print(
            "Warning: PDF may contain sensitive text outside content streams:",
            file=sys.stderr,
        )
        for item in warnings:
            lines = str(item).splitlines()
            if not lines:
                continue
            print(f"  - {lines[0]}", file=sys.stderr)
            for line in lines[1:]:
                print(f"    {line}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Rewrite PDF content streams to replace matching text with same-length characters."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python anon_pdf.py fixtures/sample.pdf \"Zürich\"\n"
            "  python anon_pdf.py fixtures/sample.pdf \"Zürich\" \"Öl\" --dry-run\n"
            "  python anon_pdf.py fixtures/sample.pdf --regex \"\\\\+41 \\\\d{2} \\\\d{3} \\\\d{2} \\\\d{2}\" \"80\\\\d\\\\d Zürich\" --regex-flags iu\n"
        ),
    )
    parser.add_argument("input_pdf", help="Path to input PDF")
    parser.add_argument("--output", help="Output PDF path (defaults to overwrite input)")
    parser.add_argument("words", nargs="*", help="Verbatim strings to replace (Unicode supported)")
    parser.add_argument(
        "--regex",
        nargs="+",
        default=[],
        help="Regex patterns to replace (case-insensitive, Unicode-aware)",
    )
    parser.add_argument(
        "--regex-flags",
        default=DEFAULT_REGEX_FLAGS,
        help="Regex flags as letters: i, m, s, u (default: iu)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Process and report replacements, but do not write output",
    )
    args = parser.parse_args()

    output_path = args.output or args.input_pdf
    regex_flags = _regex_flags_from_string(args.regex_flags)
    words = args.words
    regexes = args.regex
    unicode_normalize = DEFAULT_UNICODE_NORMALIZE
    words = [unicodedata.normalize(unicode_normalize, w) for w in words]
    regexes = [unicodedata.normalize(unicode_normalize, r) for r in regexes]
    try:
        _validate_regexes(regexes, regex_flags)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    try:
        word_counts, regex_counts = anonymize_pdf(
            args.input_pdf,
            output_path,
            words,
            regexes,
            regex_flags,
            args.dry_run,
            DEFAULT_REPLACEMENT_MODE,
            DEFAULT_REPLACEMENT_CHAR,
            match_across_operators=DEFAULT_MATCH_ACROSS_OPERATORS,
            match_joiner=DEFAULT_MATCH_JOINER,
            unicode_normalize=unicode_normalize,
            normalize_whitespace=DEFAULT_NORMALIZE_WHITESPACE,
            replacement_fallbacks=DEFAULT_REPLACEMENT_FALLBACKS,
        )
    except PdfReadError as exc:
        print(f"Error: failed to read PDF ({exc}).", file=sys.stderr)
        print("Hint: repair the PDF with qpdf, then rerun using the repaired file.", file=sys.stderr)
        print(f'Example: qpdf --linearize "{args.input_pdf}" "repaired.pdf"', file=sys.stderr)
        return 3
    if args.dry_run:
        total = sum(word_counts) + sum(regex_counts)
        print(f"Dry-run: {total} replacements would be made.")
        if args.words:
            for needle, count in zip(args.words, word_counts):
                print(f'  word "{needle}": {count}')
        if args.regex:
            for pattern, count in zip(args.regex, regex_counts):
                print(f'  regex "{pattern}": {count}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
