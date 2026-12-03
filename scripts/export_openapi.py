"""Export the live API contract without a GPU, model checkpoint or server."""

import argparse
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hold_detection.api import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the committed contract for drift.")
    args = parser.parse_args()
    target = Path(__file__).resolve().parents[1] / "docs" / "openapi.json"
    with TemporaryDirectory() as temp:
        placeholder = Path(temp) / "schema-only.pt"
        placeholder.touch()
        env = {"DEMO_API_TOKEN": "schema-only", "DEMO_SAM_WEIGHTS": str(placeholder)}
        with patch.dict(os.environ, env, clear=True):
            schema = create_app().openapi()
    output = json.dumps(schema, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if not target.is_file() or target.read_text() != output:
            parser.exit(1, "OpenAPI contract is out of date. Run scripts/export_openapi.py.\n")
    else:
        target.write_text(output)


if __name__ == "__main__":
    main()
