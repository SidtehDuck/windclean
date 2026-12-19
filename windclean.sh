#!/usr/bin/env bash
# Linux launcher: ./windclean.sh [videos...]  (no arguments opens a file picker)
exec "$(dirname "$(readlink -f "$0")")/.venv/bin/python" -m windclean.launcher "$@"
