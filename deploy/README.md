# MLPricePredictor и RagService

Демонстрация использует Qwen3 4B Instruct для генерации, BGE-M3 для эмбеддингов и Qdrant для поиска. Загружены десять вымышленных документов. Целевые 85% фактической точности не достигнуты.

- [Исходники MLPricePredictor](https://github.com/Alex725-2/MLPricePredictor)
- [Конфигурация развёртывания](.)

## Fornex

Рабочий каталог оператора — `/opt/mlpricepredictor-rag-stage-81a8471`. В нём лежат `compose.rag.yaml`, `compose.ml-rag.yaml`, `web.sh`, `ml-src/`, закрытый `.env` и `web.env`. Для ML сохраняется привычный локальный workflow Visual Studio. Production принимает секреты через окружение контейнеров.

```sh
cd /opt/mlpricepredictor-rag-stage-81a8471
docker compose -f compose.rag.yaml up -d --no-build --wait
sh web.sh up
docker compose -f compose.rag.yaml ps
sh web.sh status
```

Для первоначального наполнения выполните `docker compose -f compose.rag.yaml exec -T rag python tests/seed_demo.py` после проверки наличия моделей. Загрузчик сверяет ранее проиндексированные оригиналы и ожидает завершения каждого задания. Управление документами доступно после входа в Knowledge Base по HTTPS. Пароль оператора хранится в серверном `.env` с ограниченным доступом.

Для остановки сначала восстановите сохранённую конфигурацию Caddy `Caddyfile.before-rag` или уберите маршруты RAG с сохранением более поздних правок. Проверьте конфигурацию командой `caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile` и примените через `systemctl reload caddy`. Затем выполните команды в рабочем каталоге.

```sh
sh web.sh stop
docker compose -f compose.rag.yaml stop
```

Остановка сохраняет постоянные тома документов и SQLite, векторов и моделей. Для восстановления документов и поиска используйте согласованные копии SQLite, оригиналов и Qdrant.
