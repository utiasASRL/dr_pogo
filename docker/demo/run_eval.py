"""Run the authors' script_for_paper/eval.py without a display (it asks for the TkAgg backend)."""
import runpy

import matplotlib

matplotlib.use("Agg")
matplotlib.use = lambda *args, **kwargs: None
runpy.run_path("script_for_paper/eval.py", run_name="__main__")
