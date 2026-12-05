"""Export the live API contract without a GPU, model checkpoint or server."""

import argparse
import json
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hold_detection.api import PREFIX, create_app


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
    response = schema["paths"][f"{PREFIX}/{{job_id}}"]["get"]["responses"]["200"]
    examples = response["content"]["application/json"]["examples"]
    artifacts = {
        target: schema,
        target.parent / "examples/analysis_2d.json": examples["photo2d"]["value"],
        target.parent / "examples/analysis_3d.json": examples["wall3d"]["value"],
    }
    for path, value in artifacts.items():
        output = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
        if args.check and (not path.is_file() or path.read_text() != output):
            parser.exit(1, f"{path.name} is out of date. Run scripts/export_openapi.py.\n")
        if not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(output)


if __name__ == "__main__":
    main()
