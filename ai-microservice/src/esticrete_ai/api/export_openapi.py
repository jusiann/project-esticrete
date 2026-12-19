"""OpenAPI sözleşmesini dosyaya yazar: uv run python -m esticrete_ai.api.export_openapi"""

import json

from esticrete_ai.api.app import app
from esticrete_ai.settings import SERVICE_ROOT


def main() -> None:
    path = SERVICE_ROOT / "openapi.json"
    path.write_text(json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
