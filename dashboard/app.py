"""Compatibility entry point: an older launcher started `dashboard/app.py`.
The overview page now lives in Overview.py; this file simply runs it."""
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("Overview.py")), run_name="__main__")
