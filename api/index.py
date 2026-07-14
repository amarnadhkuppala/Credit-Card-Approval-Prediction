"""
api/index.py
------------
Vercel serverless entry point. Vercel looks for a module-level `app`
(WSGI callable) in this file, so we build one from the app factory.
"""

import os
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.server import create_app  # noqa: E402

app = create_app()
