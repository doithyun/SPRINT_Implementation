"""Session-local workaround for debugpy child-process attach hangs in Colab."""
from contextlib import nullcontext
from functools import wraps
import subprocess
import sys


def install_subprocess_workaround():
    """Retain normal subprocess behavior, except debugger argument injection.

    check_output delegates to run, so both notebook launch paths are covered.
    No changes are made to the training scripts or their Python environment.
    """
    if getattr(subprocess.run, '_sprint_debugger_workaround', False):
        return
    original_run = subprocess.run

    @wraps(original_run)
    def run(*args, **kwargs):
        monkey = sys.modules.get('_pydev_bundle.pydev_monkey')
        skip = getattr(monkey, 'skip_subprocess_arg_patch', nullcontext)
        with skip():
            return original_run(*args, **kwargs)

    run._sprint_debugger_workaround = True
    subprocess.run = run
