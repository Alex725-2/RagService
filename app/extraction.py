import json
import os
import re
import subprocess
import sys
import sysconfig
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import CHUNK_LIMIT, PAGE_LIMIT, TEXT_LIMIT


MEDIA = {".txt": "text/plain", ".md": "text/markdown", ".markdown": "text/markdown", ".pdf": "application/pdf"}
HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^ {0,3}(\x60{3,}|~{3,})(.*)$")
TOKEN = re.compile(r"[^\W_]{1,4}|[^\s]", re.UNICODE)


class InvalidDocument(ValueError):
    pass


@dataclass(frozen=True)
class Segment:
    text: str
    page: int | None = None
    section: str | None = None
    position: int = 0


def text_content(data):
    try:
        text = data.decode("utf-8-sig")
    except UnicodeError:
        raise InvalidDocument("Expected UTF-8 text") from None
    if any(unicodedata.category(char) == "Cc" and char not in "\t\r\n" for char in text):
        raise InvalidDocument("Binary content in a text document")
    return text


def validate(name, media, data):
    if (not name or len(name) > 180 or name in (".", "..") or name[-1] in ". "
            or any(char in '/\\:<>"|?*' or unicodedata.category(char).startswith("C") for char in name)):
        raise InvalidDocument("Invalid file name")
    expected = MEDIA.get(Path(name).suffix.lower())
    aliases = {"text/markdown": {"text/plain", "text/x-markdown"}}.get(expected, set())
    if expected is None or media not in {expected, "application/octet-stream", *aliases}:
        raise InvalidDocument("Unsupported document format")
    if expected == "application/pdf":
        if not re.match(rb"%PDF-[12]\.[0-9][\r\n]", data):
            raise InvalidDocument("Invalid PDF signature")
    else:
        text_content(data)
    return expected


def markdown(text):
    headings = {}
    fence = None
    section = None
    start = position = 0
    for line in text.splitlines(keepends=True):
        marker = FENCE.match(line)
        if marker:
            marks, tail = marker.groups()
            if fence is None:
                fence = marks
            elif marks[0] == fence[0] and len(marks) >= len(fence) and not tail.strip():
                fence = None
        match = HEADING.match(line) if not marker and fence is None else None
        if match:
            if position > start:
                yield Segment(text[start:position], section=section, position=start)
            level = len(match[1])
            headings = {depth: name for depth, name in headings.items() if depth < level}
            headings[level] = match[2].strip()[:160]
            section = " / ".join(headings.values())[:500]
            start = position
        position += len(line)
    if start < len(text):
        yield Segment(text[start:], section=section, position=start)


def pdf_pages(path):
    from pypdf import PdfReader, filters

    # Предел распакованных потоков действует до извлечения текста.
    for name in (
        "ZLIB_MAX_OUTPUT_LENGTH", "LZW_MAX_OUTPUT_LENGTH", "RUN_LENGTH_MAX_OUTPUT_LENGTH",
        "JBIG2_MAX_OUTPUT_LENGTH", "MAX_DECLARED_STREAM_LENGTH", "MAX_ARRAY_BASED_STREAM_OUTPUT_LENGTH",
    ):
        setattr(filters, name, 12 * 1024 * 1024)
    reader = PdfReader(path, strict=True)
    if reader.is_encrypted:
        raise InvalidDocument("Encrypted PDF")
    if len(reader.pages) > PAGE_LIMIT:
        raise InvalidDocument("Too many PDF pages")
    length = 0
    for number, page in enumerate(reader.pages, 1):
        content = page.extract_text().strip()
        length += len(content)
        if length > TEXT_LIMIT:
            raise InvalidDocument("Extracted text limit exceeded")
        if content:
            yield Segment(content, page=number)


def extract(path, media):
    if media == "application/pdf":
        try:
            project = Path(__file__).resolve().parents[1]
            # На Windows прямой запуск базового интерпретатора исключает дочерний
            # процесс venv-редиректора. Пакеты по-прежнему берутся из .venv сервиса.
            launch = ("import runpy,sys; sys.path[:0]=sys.argv[1:3]; "
                      "sys.argv=sys.argv[2:]; runpy.run_module('app.extraction',run_name='__main__')")
            env = {key: value for key, value in os.environ.items() if key != "RAG_INTERNAL_TOKEN"}
            output = subprocess.run(
                [sys._base_executable, "-I", "-c", launch, str(project), sysconfig.get_path("purelib"), str(path)],
                cwd=project, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=30, check=True,
                env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            segments = [Segment(**item) for item in json.loads(output.stdout)]
        except (subprocess.SubprocessError, ValueError):
            raise InvalidDocument("PDF extraction failed") from None
    else:
        text = text_content(path.read_bytes())
        if len(text) > TEXT_LIMIT:
            raise InvalidDocument("Extracted text limit exceeded")
        segments = list(markdown(text)) if media == "text/markdown" else [Segment(text)]
    if not any(segment.text.strip() for segment in segments):
        raise InvalidDocument("Document contains no text")
    return segments


def split(segments, size, overlap):
    chunks = []
    for segment in segments:
        tokens = list(TOKEN.finditer(segment.text))
        for start in range(0, len(tokens), size - overlap):
            finish = min(start + size, len(tokens))
            first = tokens[start].start()
            last = tokens[finish - 1].end()
            chunks.append(Segment(segment.text[first:last], segment.page, segment.section,
                                  segment.position + first))
            if len(chunks) > CHUNK_LIMIT:
                raise InvalidDocument("Chunk limit exceeded")
            if finish == len(tokens):
                break
    return chunks


if __name__ == "__main__":
    print(json.dumps([asdict(page) for page in pdf_pages(Path(sys.argv[1]))], ensure_ascii=True))
