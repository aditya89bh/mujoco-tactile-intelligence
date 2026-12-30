"""Allows ``python -m tactile_intelligence``, which mjpython needs on macOS."""

from tactile_intelligence.cli import main

raise SystemExit(main())
