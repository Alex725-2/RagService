# MLPricePredictor и RagService

Демонстрация использует Qwen3 4B Instruct для генерации, BGE-M3 для эмбеддингов и Qdrant для поиска. Загружены десять вымышленных документов. Целевые 85% фактической точности не достигнуты.

- [Исходники MLPricePredictor](https://github.com/Alex725-2/MLPricePredictor)
- [Исходники RagService и профиль развёртывания](https://github.com/Alex725-2/RagService)
- [RAG Assistant](https://ml.investment-tracker.ru/rag) и [Knowledge Base](https://ml.investment-tracker.ru/knowledge)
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

## Проверки выпуска

Публичные страницы, предпросмотр и скачивание оригинала, вход администратора, блокировка записи без сессии, одиночный и пакетный прогнозы прошли. Edge подтвердил рендер формы RAG Assistant. История перенаправляет с `/history` и возвращает HTTP 403 через API. Investment Tracker, OrderFlow и RoyaltyFlow сохранили HTTP 200, Securities Repository — HTTP 401.

Контрольный запрос о гарантии вернул 36 месяцев или 90 000 км. Ссылка на фрагмент открылась. Запрос занял 46,42 с, скорость Ollama составила 3,59 токена/с. Во время запроса Ollama использовал до 3 452 МиБ RAM и 201% CPU при квоте в два vCPU. Минимум доступной памяти на VPS — 3 443 МиБ, остаток диска — 9,7 ГБ. Перезапусков и OOM в пяти контейнерах выпуска не обнаружено.

Операторская копия `backups/20261227T092646Z` содержит SQLite, оригиналы и снимок Qdrant. Проверены целостность SQLite, читаемость архива и контрольные суммы всех трёх файлов. Пробное восстановление подтвердило 10 записей SQLite, 10 оригиналов с совпавшими контрольными суммами и 30 точек в изолированном Qdrant.
