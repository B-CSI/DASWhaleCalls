"""Gate that renders every cross-cluster figure and measures it, instead of trusting the source.

Why this exists as a test and not as a scratch script: the amplitude figure was declared ready twice on
the strength of checks that could not see the defect. One counted tokens in the source while the
suptitle ran 2132 px across a 1650 px canvas. Another rebuilt the layout by hand and so measured its
own reimplementation rather than the function under test. A third located captions via axis.title,
which set_title(loc="left") never writes to, and therefore compared two empty strings and reported OK.

The rule this encodes: a figure is correct when its rendered geometry says so. Every check here can
fail, and each prints what it measured rather than a bare boolean.

Three properties are checked on the real PNG the driver writes:
  1. nothing is clipped at the canvas edge, with the ink mask gated so an empty mask cannot masquerade
     as a clean edge (plt.imread returns float [0,1]; a 0-255 threshold empties it);
  2. no text artist overlaps another in the same panel, and captions do not overlap each other across
     panels - the rotated-ylabel defect was invisible to a per-panel test;
  3. no figure is left open, because the driver must never open a window on the user's desktop.

Run from the repository root:  python tests/test_figures.py
"""

import io
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

# Before pyplot is reachable anywhere: keeps every plot off the desktop.
from headless import force_test_mode  # noqa: E402

force_test_mode()

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config.parameters as das_params  # noqa: E402

SOURCE = os.path.join(ROOT, "4_Note_stacking.py")

CHECKS = []


def check(name):
    """Register a test function; failures are collected, not raised, so all are reported."""
    def decorator(function):
        CHECKS.append((name, function))
        return function
    return decorator


def load_figure_functions():
    """Exec the driver's figure cells into a namespace, the way the kernel does.

    The driver is not importable: it is a notebook-style script whose cells run in order. Only the
    cells that define the plotting functions are needed, and they are self-contained apart from the
    imports cell.
    """
    text = io.open(SOURCE, encoding="utf-8").read()
    lines = text.splitlines(keepends=True)
    markers = [k for k, line in enumerate(lines) if line.lstrip().startswith("# %%")]
    wanted = ("# %% IMPORTS", "# %% FIGURE FUNCTIONS", "# %% CROSS-CLUSTER FEATURE COMPARISON")
    namespace = {"__file__": SOURCE, "__name__": "__main__"}
    for index, start in enumerate(markers):
        end = markers[index + 1] if index + 1 < len(markers) else len(lines)
        header = lines[start].strip()
        if header.startswith(wanted):
            exec(compile("".join(lines[start:end]), SOURCE, "exec"), namespace)
    return namespace


def render(namespace, function_name, *args):
    """Call a driver figure function and return (png path, the figure it drew).

    The figure is captured on its way to savefig: the functions close what they draw, so without this
    there is nothing left to measure. savefig does not install a renderer-bearing canvas, hence the
    explicit FigureCanvasAgg.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    captured = {}
    real_savefig = matplotlib.figure.Figure.savefig

    def capture(self, path, *a, **kw):
        captured["figure"] = self
        captured["path"] = path
        return real_savefig(self, path, *a, **kw)

    matplotlib.figure.Figure.savefig = capture
    try:
        namespace[function_name](*args)
    finally:
        matplotlib.figure.Figure.savefig = real_savefig

    figure = captured.get("figure")
    if figure is not None:
        FigureCanvasAgg(figure)
        figure.canvas.draw()
    return captured.get("path"), figure


def ink_mask(path):
    """Boolean mask of non-background pixels, with the dtype scale detected rather than assumed."""
    image = plt.imread(path)
    scale = 255.0 if image.dtype == np.uint8 else 1.0
    background = image[0, 0, :3].astype(float)
    distance = np.abs(image[:, :, :3].astype(float) - background).sum(axis=2)
    return distance > 0.12 * scale


def boxes_overlap(a, b):
    return (min(a.x1, b.x1) - max(a.x0, b.x0)) > 0 and (min(a.y1, b.y1) - max(a.y0, b.y0)) > 0


# The caption strings, duplicated from the driver on purpose. If they are imported from the code under
# test, a rename there makes the caption check vacuous, which is exactly how the last false pass
# happened: set_title(loc="left") writes to axis._left_title, not axis.title, so reading the wrong
# slot compares two empty strings and reports success.
PANEL_LABELS = {
    "note_over_bg": "Note / background envelope ratio",
    "p2p_med": "Raw window peak-to-peak",
    "noise_med": "Pre-event background level",
}


def find_caption(axis, key):
    """The caption for a panel, or None. All three title slots: loc="left" uses _left_title."""
    for artist in list(axis.texts) + [axis.title, axis._left_title, axis._right_title]:
        if artist.get_text().startswith(PANEL_LABELS[key]):
            return artist
    return None


def find_comment(axis, key):
    """The explanatory line for a panel, or None. Selected by content, not by length."""
    for artist in list(axis.texts) + [axis.title, axis._left_title, axis._right_title]:
        text = artist.get_text()
        if text and len(text) > 40 and not text.startswith(PANEL_LABELS[key]):
            return artist
    return None


@check("amplitude figure: nothing clipped at the canvas edge")
def test_amplitude_not_clipped(results_dir):
    path = os.path.join(results_dir, "4_note_amplitude_type_test.png")
    if not os.path.exists(path):
        return False, f"{os.path.basename(path)} was not written"
    ink = ink_mask(path)
    total = int(ink.sum())
    height, width = ink.shape
    # A mask this small means the check is blind, not that the figure is clean.
    if total < 5000:
        return False, f"ink mask holds only {total} px: the check cannot see the figure"
    edges = {"top": ink[:2, :], "bottom": ink[-2:, :], "left": ink[:, :2], "right": ink[:, -2:]}
    offenders = {name: int(strip.sum()) for name, strip in edges.items() if strip.sum()}
    columns = np.where(ink.any(axis=0))[0]
    spare = f"{columns.min()} px left, {width - 1 - columns.max()} px right"
    if offenders:
        return False, f"clipped at {offenders}"
    return True, f"{total} ink px, nothing on any edge, {spare} spare"


@check("amplitude figure: no text collides inside a panel, none across panels")
def test_amplitude_text(namespace, results_dir):
    amp = pd.read_csv(os.path.join(results_dir, "4_note_amplitude.csv"))
    path, figure = render(namespace, "plot_amplitude_test", amp, das_params.stack_method,
                          das_params.PlotConfig(), results_dir)
    if figure is None:
        return False, "the function did not reach savefig"
    renderer = figure.canvas.get_renderer()
    keys = tuple(PANEL_LABELS)
    problems = []

    captions = []
    for axis, key in zip(figure.axes, keys):
        axes_box = axis.get_window_extent(renderer)
        caption = find_caption(axis, key)
        comment = find_comment(axis, key)
        if caption is None:
            problems.append(f"{key}: no caption artist found, the check would be vacuous")
            continue
        if comment is None:
            problems.append(f"{key}: no commentary artist found")
        captions.append(caption.get_window_extent(renderer))

        # The commentary now lives outside the axes, on the caption's row, so the collision it can
        # still produce is with the caption itself.
        if caption is not None and comment is not None:
            cap_box = caption.get_window_extent(renderer)
            com_box = comment.get_window_extent(renderer)
            if boxes_overlap(cap_box, com_box):
                problems.append(f"{key}: commentary overlaps the caption on their shared row")

        # An extreme label may not hit the legend or leave its panel. It may hang below the axes
        # floor: the minimum's label is drawn 14 px under its point on purpose, and ends 2.2 px past
        # the floor, which is what keeps it off the marker.
        frame = amp.sort_values("cluster_id").reset_index(drop=True)
        values = pd.to_numeric(frame[key], errors="coerce")
        order = np.argsort(values.to_numpy())
        legend = axis.get_legend()
        leg = legend.get_window_extent(renderer) if legend else None
        for rank in (int(order[0]), int(order[-1])):
            cluster_id = str(int(frame["cluster_id"].iloc[rank]))
            artist = [t for t in axis.texts if t.get_text() == cluster_id]
            if not artist:
                problems.append(f"{key}: extreme cluster {cluster_id} is not labelled")
                continue
            box = artist[0].get_window_extent(renderer)
            if box.x0 < axes_box.x0 - 1 or box.x1 > axes_box.x1 + 1 or box.y1 > axes_box.y1 + 1:
                problems.append(f"{key}: label {cluster_id} leaves its panel sideways or above")
            if leg is not None and boxes_overlap(box, leg):
                problems.append(f"{key}: label {cluster_id} sits on the legend")

    for first in range(len(captions)):
        for second in range(first + 1, len(captions)):
            if boxes_overlap(captions[first], captions[second]):
                problems.append(f"captions {first} and {second} overlap across panels")

    plt.close(figure)
    if problems:
        return False, "; ".join(problems)
    return True, "3 captions, 6 extreme labels, no overlap anywhere"


@check("amplitude figure: no data marker hidden under commentary")
def test_amplitude_markers(namespace, results_dir):
    amp = pd.read_csv(os.path.join(results_dir, "4_note_amplitude.csv"))
    _, figure = render(namespace, "plot_amplitude_test", amp, das_params.stack_method,
                       das_params.PlotConfig(), results_dir)
    renderer = figure.canvas.get_renderer()
    frame = amp.sort_values("cluster_id").reset_index(drop=True)
    hidden = []
    for axis, key in zip(figure.axes, PANEL_LABELS):
        comment = find_comment(axis, key)
        if comment is None:
            hidden.append(f"{key}: commentary missing")
            continue
        box = comment.get_window_extent(renderer)
        # axhspan adds a PATCH, not a Line2D, so ax.lines holds the axhline and then the trace.
        trace = axis.lines[-1]
        points = axis.transData.transform(
            np.column_stack([trace.get_xdata(), trace.get_ydata()]))
        inside = [int(cid) for point, cid in zip(points, frame["cluster_id"])
                  if box.y0 - 5 <= point[1] <= box.y1 + 5 and box.x0 <= point[0] <= box.x1]
        if inside:
            hidden.append(f"{key}: clusters {inside} under the commentary")
    plt.close(figure)
    if hidden:
        return False, "; ".join(hidden)
    return True, "commentary is outside the axes, so no marker can fall under it"


@check("scatter and by-cluster figures: written and not clipped")
def test_other_cross_cluster_figures(results_dir):
    expected = ("4_note_feature_scatter.png",
                "4_note_features_by_cluster_frequency.png",
                "4_note_features_by_cluster_shape.png",
                "4_note_features_by_cluster_sweep.png",
                "4_note_amplitude_type_test.png")
    missing, clipped = [], []
    for name in expected:
        path = os.path.join(results_dir, name)
        if not os.path.exists(path):
            missing.append(name)
            continue
        ink = ink_mask(path)
        if int(ink.sum()) < 2000:
            clipped.append(f"{name} (ink mask holds {int(ink.sum())} px)")
            continue
        for side, strip in (("top", ink[:2, :]), ("bottom", ink[-2:, :]),
                            ("left", ink[:, :2]), ("right", ink[:, -2:])):
            if int(strip.sum()) > 40:
                clipped.append(f"{name} at {side}")
    if missing or clipped:
        return False, f"missing {missing}; clipped {clipped}"
    return True, f"{len(expected)} figures, all present, none clipped"


def main():
    results_dir = os.path.join(ROOT, "results")
    if not os.path.isdir(results_dir):
        print(f"[test_figures] {results_dir} does not exist: run the driver first, e.g."
              "  python .temp\\run_cells.py")
        return 2
    if not os.path.exists(os.path.join(results_dir, "4_note_amplitude.csv")):
        print("[test_figures] results/4_note_amplitude.csv is missing: run the driver first.")
        return 2

    namespace = load_figure_functions()
    failures = 0
    print(f"[test_figures] measuring rendered figures in {results_dir}")
    for name, function in CHECKS:
        try:
            wanted = function.__code__.co_varnames[:function.__code__.co_argcount]
            arguments = []
            if "namespace" in wanted:
                arguments.append(namespace)
            if "results_dir" in wanted:
                arguments.append(results_dir)
            ok, detail = function(*arguments)
        except Exception as error:  # a crash in a check is a failure, never a pass
            ok, detail = False, f"{type(error).__name__}: {error}"
        failures += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}\n         {detail}")

    open_figures = plt.get_fignums()
    leaked = 1 if open_figures else 0
    print(f"  [{'PASS' if not open_figures else 'FAIL'}] no figure left open"
          f"\n         open at exit: {open_figures}")
    failures += leaked
    print(f"\n{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
