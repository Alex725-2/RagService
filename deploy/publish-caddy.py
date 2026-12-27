"""Подготовить конфигурацию Caddy для уже проверенного RAG-шлюза."""

import sys
from pathlib import Path


def update(config: str) -> str:
    site = "ml.investment-tracker.ru {"
    upstream = "127.0.0.1:18081"
    rag_upstream = "127.0.0.1:18082"
    start = config.index(site)
    end = config.index("\n}", start) + len("\n}")
    block = config[start:end]
    pages = "/guide /profiling"
    static = f"reverse_proxy @static {upstream} {{"
    page_proxy = f"reverse_proxy @pages {upstream} {{"
    if any(block.count(anchor) != 1 for anchor in (pages, static, page_proxy)):
        raise ValueError("Действующая конфигурация ML отличается от проверенного шаблона")
    if "@rag_api" in block:
        raise ValueError("Маршрут RAG уже добавлен")
    block = block.replace(
        pages,
        pages + " /rag /llm /knowledge /rag-compare /rag-diagnostics",
    ).replace(
        page_proxy,
        f"reverse_proxy @pages {rag_upstream} {{",
    ).replace(
        static,
        f"""reverse_proxy @static {rag_upstream} {{
			@asset_missing status 404
			handle_response @asset_missing {{
				reverse_proxy {upstream}
			}}""",
    ).replace(
        f"\t\treverse_proxy /health {upstream} {{",
        f"""\t\t@rag_api path /api/v1/rag/*
		reverse_proxy @rag_api {rag_upstream} {{
			header_up X-Forwarded-For {{http.request.remote.host}}
			header_up X-Forwarded-Proto https
		}}
		reverse_proxy /health {upstream} {{""",
    )
    if "@rag_api" not in block:
        raise ValueError("Не найдено место для маршрута API RAG")
    return config[:start] + block + config[end:]


if __name__ == "__main__":
    source, candidate = map(Path, sys.argv[1:])
    candidate.write_text(update(source.read_text(encoding="utf-8")), encoding="utf-8")
