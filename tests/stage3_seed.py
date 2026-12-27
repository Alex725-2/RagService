import os
import secrets
from pathlib import Path

from tests.seed_demo import seed
from tests.stage2_live import process

if __name__ == "__main__":
    token = secrets.token_hex(32)
    env = os.environ | {"RAG_INTERNAL_TOKEN": token}
    log = Path(".tmp") / "seed.log"
    log.parent.mkdir(exist_ok=True)
    with process(["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "18002"],
                 env, log, app=True):
        base = "http://127.0.0.1:18002"
        result = seed(base, token)
        assert seed(base, token) == result
        print(f"Demo documents ready: {len(result)}; second run created no duplicates")
