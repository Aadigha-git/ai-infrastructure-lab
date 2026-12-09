import json
import sys
from dataclasses import asdict

from local_inference_platform.runtime import RuntimeConfig, check_runtime


def main():
    config = RuntimeConfig.from_env()
    report = check_runtime(config)

    print(json.dumps(asdict(report), indent=2))

    if report.status != "healthy":
        sys.exit(1)


if __name__ == "__main__":
    main()
