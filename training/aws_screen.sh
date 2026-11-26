#!/bin/sh
# One candidate directory per line. Relative paths are based at the repo root.
exec python3 "$(dirname "$0")/aws_screen.py" "$@"
