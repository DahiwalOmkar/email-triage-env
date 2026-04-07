# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
FastAPI application for the Email Triage Environment.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Enable the built-in OpenEnv web interface in deployed environments
os.environ.setdefault("ENABLE_WEB_INTERFACE", "true")

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required for the web interface. Install dependencies with 'uv sync'"
    ) from e

from openenv.core.env_server import Environment  # type: ignore[import]
from email_triage_env.server.env import EmailTriageEnv
from email_triage_env.models import EmailTriageAction, EmailTriageObservation


# Create the app
def make_env() -> Environment:
    return EmailTriageEnv()

app = create_app(
    make_env,
    EmailTriageAction,
    EmailTriageObservation,
    env_name="email_triage_env",
    max_concurrent_envs=1,
)


def main(host: str = "0.0.0.0", port: int = int(os.environ.get("PORT", 7860))):
    """Entry point for direct execution."""
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)