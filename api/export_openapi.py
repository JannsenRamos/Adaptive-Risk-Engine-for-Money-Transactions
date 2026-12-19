"""Write the OpenAPI schema to stdout without starting the server or loading artifacts."""

import json
import sys

from api.main import create_app

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
json.dump(create_app().openapi(), sys.stdout, indent=2, ensure_ascii=False)
