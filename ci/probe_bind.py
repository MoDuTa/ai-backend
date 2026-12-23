"""Run inside the inspected inference image, preserving its predictor arguments."""

import sys
import tempfile
from unittest.mock import patch


def verify(seoul, uvicorn):
    with tempfile.TemporaryDirectory() as folder:
        args = [*sys.argv, "--drive-root", folder, "--day", "2026-01-01", "--tenant-id", "001"]
        with (
            patch.object(sys, "argv", args),
            patch.object(seoul, "seoul_app", return_value=object()) as app,
            patch.object(uvicorn, "run") as server,
        ):
            seoul.main()
            app.assert_called_once()
            server.assert_called_once()
            options = server.call_args.kwargs
            if (options["host"], options["port"]) != ("127.0.0.1", 8000):
                raise ValueError("unexpected default host or port")


if __name__ == "__main__":
    import uvicorn

    from ai_backend.api import seoul

    verify(seoul, uvicorn)
