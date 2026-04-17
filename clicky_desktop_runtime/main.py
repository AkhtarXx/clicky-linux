from __future__ import annotations

import sys

from .core import DesktopConfig, load_runtime_dependencies, parse_arguments, validate_worker_url
from .desktop_app import create_desktop_app


def main() -> int:
    parsed_arguments = parse_arguments()

    try:
        worker_url = validate_worker_url(parsed_arguments.worker_url)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    try:
        dependencies = load_runtime_dependencies()
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        return 2

    desktop_config = DesktopConfig(
        worker_url=worker_url,
        model=parsed_arguments.model,
        show_cursor_enabled=parsed_arguments.show_cursor_enabled,
        no_tts=parsed_arguments.no_tts,
        system_prompt=parsed_arguments.system_prompt,
        voice_provider=parsed_arguments.voice_provider,
    )

    try:
        return int(create_desktop_app(desktop_config, dependencies))
    except Exception as error:
        print(f"Fatal desktop runtime error: {error}", file=sys.stderr)
        return 1
