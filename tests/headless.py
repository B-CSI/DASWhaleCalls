"""Headless matplotlib for tests and helper scripts.

Imported at the top of every test and scratch script in this repository so that no plot
window ever opens on the user's desktop. matplotlib.use() must run before pyplot is
imported, which is why this is a separate module rather than a line inside each script:
a single forgotten import would bring the windows back.

force_test_mode() also installs a no-op on pyplot.show(). The note-stage driver no longer
calls show() at all, but the guard stays because it still covers the older scripts and any
library function called with plotter=True, which do.
"""

import os


def force_headless():
    """Select a non-interactive matplotlib backend. Call before importing pyplot."""
    import matplotlib

    matplotlib.use("Agg")


def force_test_mode():
    """Headless backend plus a neutralised pyplot.show().

    Returns
    -------
    matplotlib.figure.Figure
        The Figure class, for callers that need to construct figures explicitly.

    Note
    ----
    This also installs an atexit hook that keeps pyplot.show() neutral for the rest of the
    process. Older scripts in this repository still call plt.show() for interactive use,
    so the suppression has to happen at runtime rather than by editing them. The note-stage
    driver (4_Note_stacking.py) does not call show() at all.
    """
    force_headless()
    import atexit
    import matplotlib.pyplot as plt

    plt.show = lambda *args, **kwargs: None
    plt.switch_backend("Agg")

    def _keep_suppressed():
        # Re-assert after any module that may have rebound it during the run.
        plt.show = lambda *args, **kwargs: None

    atexit.register(_keep_suppressed)
    return plt


def repo_root():
    """Absolute path of the repository root, computed from this file's location."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
