"""Standard-library-only schema check; never opens data or submits a job."""
import argparse
import json
from pathlib import Path

from .common import digest, load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        cfg = load_config(args.config)
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps({"experiment_config": str(Path(args.config).resolve()),
        "configuration_sha256": digest(cfg), "splits": cfg["splits"],
        "validation_scope": "configuration schema only; prepared data not yet checked"}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
