"""Fetch a finished GitHub Actions run, check it, and build its figures.

    python scripts/fetch_run.py                      # latest run, filed under the name it was given
    python scripts/fetch_run.py --name baseline      # the latest run with that name
    python scripts/fetch_run.py --name baseline uniform_gamma drop2024   # several, one after another
    python scripts/fetch_run.py --scenario default   # file under a different name
    python scripts/fetch_run.py --run-id 12345678

Downloads land in ``results/raw/<scenario>/g<gamma>/`` and figures in
``results/figs/<scenario>/g<gamma>_{capacity,energy,contract}.png`` (``--format pdf`` for
the paper).  The gamma is read from the
downloaded results themselves (``gamma_requested``), not guessed from the run, so the folder
name always matches what was actually solved.

A scenario is a set of --param overrides; give each one its own name.  Results are keyed by
(regime, gamma) with no scenario field, so two scenarios must never share a directory tree -
that is what the per-scenario level is for.

The scenario name defaults to the run name typed into the workflow form (saved in the run's
``run-info`` artifact).  Existing results are never overwritten: if
``results/raw/<name>/g<gamma>`` already exists the name gets a numeric suffix (``<name>1``,
``<name>2``, ...) unless ``--overwrite`` is passed.  A run that is already on disk (same run id)
is not downloaded again.

Requires the GitHub CLI (`winget install --id GitHub.cli`, then `gh auth login`).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import check_results  # noqa: E402

WORKFLOW = "run-model.yml"
RAW_DIR = os.path.join("results", "raw")     # downloaded artifacts, one dir per scenario/gamma
FIG_DIR = os.path.join("results", "figs")    # figures, one dir per scenario


def _run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, cwd=ROOT, **kw)


def _gh_json(args):
    out = subprocess.run(["gh", *args], check=True, text=True, capture_output=True, cwd=ROOT).stdout
    return json.loads(out)


def _replace_dir(dest):
    """Clear ``dest``, tolerating Windows/OneDrive file locks.

    OneDrive holds handles on files while it syncs, so a recursive delete fails intermittently
    with PermissionError.  Retry briefly, then fall back to renaming the old directory aside
    rather than failing the fetch - nothing is ever lost, and the move can be cleaned up later.
    """
    def _clear_readonly(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    for attempt in range(4):
        try:
            shutil.rmtree(dest, onerror=_clear_readonly)
            return
        except (PermissionError, OSError):
            time.sleep(0.5 * (attempt + 1))
    aside = f"{dest}.old-{time.strftime('%Y%m%d-%H%M%S')}"
    try:
        os.rename(dest, aside)
        print(f"  could not delete {os.path.basename(dest)} (file lock - OneDrive?); moved it to "
              f"{os.path.basename(aside)}")
    except OSError as e:
        raise SystemExit(
            f"{dest} exists and cannot be removed or renamed ({e}). "
            "Close anything using it (Explorer, an editor, OneDrive sync) and retry, "
            "or delete it by hand.")


def require_gh():
    if shutil.which("gh") is None:
        raise SystemExit("the GitHub CLI is not installed or not on PATH.\n"
                         "  winget install --id GitHub.cli\n"
                         "then open a NEW terminal and run:  gh auth login")


def latest_run(workflow=WORKFLOW):
    runs = _gh_json(["run", "list", "--workflow", workflow, "--limit", "10",
                     "--json", "databaseId,status,conclusion,createdAt,displayTitle"])
    if not runs:
        raise SystemExit(f"no runs found for {workflow}")
    done = [r for r in runs if r["status"] == "completed"]
    if not done:
        raise SystemExit(f"the most recent {workflow} run is still {runs[0]['status']}; wait for it "
                         "to finish (gh run watch)")
    return done[0]


def runs_by_name(name, workflow=WORKFLOW, limit=200):
    """The most recent completed run whose title (the run name typed into the form) is ``name``."""
    runs = _gh_json(["run", "list", "--workflow", workflow, "--limit", str(limit),
                     "--json", "databaseId,status,conclusion,createdAt,displayTitle"])
    hits = [r for r in runs if _clean_name(r["displayTitle"]) == _clean_name(name)]
    done = [r for r in hits if r["status"] == "completed"]
    if done:
        return done[0]
    if hits:
        raise SystemExit(f"run {name!r} is still {hits[0]['status']}; wait for it to finish (gh run watch)")
    recent = ", ".join(dict.fromkeys(r["displayTitle"] for r in runs[:15]))
    raise SystemExit(f"no {workflow} run named {name!r} among the last {limit}. Recent run names: {recent}\n"
                     "  (runs dispatched before the run_name field existed are titled by commit; "
                     "fetch those with --run-id)")


def already_fetched(scenario, gamma, run_id):
    """The existing results/raw/<scenario>[N]/g<gamma> folder holding this run id, if any."""
    pattern = os.path.join(ROOT, RAW_DIR, glob.escape(scenario) + "*", f"g{gamma:g}")
    for d in sorted(glob.glob(pattern)):
        for fn in glob.glob(os.path.join(d, "**", "run_info.json"), recursive=True):
            with open(fn) as fh:
                if str(json.load(fh).get("run_id")) == str(run_id):
                    return d
    return None


def _clean_name(name):
    """A folder-safe scenario name: spaces become underscores, anything else odd is dropped."""
    return re.sub(r"[^A-Za-z0-9._-]", "", name.strip().replace(" ", "_"))


def run_name_of(stage):
    """The name typed into the workflow form, from the run-info artifact (None for older runs)."""
    for fn in glob.glob(os.path.join(stage, "**", "run_info.json"), recursive=True):
        with open(fn) as fh:
            name = json.load(fh).get("run_name") or ""
        if _clean_name(name):
            return _clean_name(name)
    return None


def free_scenario(scenario, gamma):
    """``scenario`` if results/raw/<scenario>/g<gamma> is free, else the first free <scenario>N."""
    def taken(s):
        return os.path.exists(os.path.join(ROOT, RAW_DIR, s, f"g{gamma:g}"))
    if not taken(scenario):
        return scenario
    n = 1
    while taken(f"{scenario}{n}"):
        n += 1
    return f"{scenario}{n}"


def gamma_of(rows):
    gs = sorted({r.get("gamma_requested", r.get("gamma")) for r in rows})
    if len(gs) != 1:
        raise SystemExit(f"this run contains several gammas ({', '.join(format(g, 'g') for g in gs)}); "
                         "fetch_run expects one dispatch = one gamma. Sort it manually, or fetch a "
                         "run that did not also sweep.")
    return gs[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--name", nargs="+", help="run name(s) typed into the workflow form; each is "
                                                 "fetched (latest completed run of that name) and plotted")
    which.add_argument("--run-id", help="which run to fetch (default: the most recent completed one)")
    ap.add_argument("--scenario", help="name under results/raw/ and results/figs/ "
                                       "(default: the run name given in the workflow form)")
    ap.add_argument("--workflow", default=WORKFLOW)
    ap.add_argument("--panel-width", type=float, default=4.5, help="inches per gamma panel")
    ap.add_argument("--format", default="png", choices=["png", "pdf", "svg"],
                    help="png by default (quick to eyeball); use pdf for the paper")
    ap.add_argument("--no-figures", action="store_true", help="download and check only")
    ap.add_argument("--force-figures", action="store_true",
                    help="build figures even if the check found problems")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing target directory instead of adding a numeric suffix")
    args = ap.parse_args(argv)
    if args.scenario and args.name and len(args.name) > 1:
        raise SystemExit("--scenario renames one run; with several --name values each is filed under its own name")

    require_gh()

    if args.name:
        runs = [runs_by_name(n, args.workflow) for n in args.name]
    elif args.run_id:
        runs = [_gh_json(["run", "view", args.run_id, "--json",
                          "databaseId,status,conclusion,createdAt,displayTitle"])]
    else:
        runs = [latest_run(args.workflow)]

    codes = []
    for run in runs:
        if len(runs) > 1:
            print("\n" + "=" * 78)
        codes.append(fetch_one(run, args))
    if len(runs) > 1:
        print("\n" + "=" * 78)
        for run, code in zip(runs, codes):
            print(f"  {run['displayTitle']:30s} {'OK' if code == 0 else 'PROBLEMS - see above'}")
    return max(codes)


def fetch_one(run, args):
    """Download, check and plot one run.  Returns 0 if it is complete and converged."""
    print(f"run {run['databaseId']}  {run['createdAt']}  {run['conclusion']}  {run['displayTitle']}")
    if run["conclusion"] not in ("success", "neutral"):
        print(f"  NOTE: this run's conclusion is {run['conclusion']!r} - some matrix jobs may be "
              "missing. The check below will say which.")

    # Download to a staging directory first: the gamma, and therefore the final path, is only
    # known once the results are on disk.
    stage = tempfile.mkdtemp(prefix="eqrun_")
    try:
        print(f"downloading artifacts for run {run['databaseId']} ...")
        for attempt in range(3):            # network hiccups: retry, then give up on this run only
            try:
                _run(["gh", "run", "download", str(run["databaseId"]), "-D", stage])
                break
            except subprocess.CalledProcessError:
                shutil.rmtree(stage, ignore_errors=True)
                os.makedirs(stage, exist_ok=True)
                if attempt == 2:
                    print(f"  download failed three times; skipping run {run['databaseId']} "
                          f"(re-run: python scripts/fetch_run.py --run-id {run['databaseId']})")
                    return 1
                print("  download failed; retrying ...")
                time.sleep(5 * (attempt + 1))
        rows = check_results.load_rows([stage])
        if not rows:
            print("downloaded, but no row_*.json found - did the regime jobs fail?")
            return 1
        gamma = gamma_of(rows)

        scenario = _clean_name(args.scenario) if args.scenario else run_name_of(stage)
        while not scenario:            # runs from before the run-name field, or push runs
            scenario = _clean_name(input("scenario folder name (e.g. default, high_voll): "))
        prior = None if args.overwrite else already_fetched(scenario, gamma, run["databaseId"])
        if prior:
            print(f"  already on disk as {os.path.relpath(prior, ROOT)}; not downloading it again")
            dest = prior
            scenario = os.path.basename(os.path.dirname(prior))
        else:
            if args.overwrite:
                dest = os.path.join(ROOT, RAW_DIR, scenario, f"g{gamma:g}")
                if os.path.exists(dest):
                    _replace_dir(dest)
            else:
                requested = scenario
                scenario = free_scenario(scenario, gamma)
                if scenario != requested:
                    print(f"  {RAW_DIR}/{requested}/g{gamma:g} already exists; filing this run as "
                          f"{scenario!r} instead (pass --overwrite to replace it)")
                dest = os.path.join(ROOT, RAW_DIR, scenario, f"g{gamma:g}")
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            shutil.move(stage, dest)
            stage = None
            print(f"-> {os.path.relpath(dest, ROOT)}")
    finally:
        if stage and os.path.isdir(stage):
            shutil.rmtree(stage, ignore_errors=True)

    print()
    _, problems = check_results.check([dest])
    if problems:
        print("PROBLEMS")
        for p in problems:
            print("  *", p)
    else:
        print("OK: every expected regime present and converged.")

    if args.no_figures:
        return 1 if problems else 0
    if problems and not args.force_figures:
        print("\nnot building figures from an incomplete or non-converged run.\n"
              "  re-dispatch the failed regimes, or pass --force-figures to plot anyway.")
        return 1

    figdir = os.path.join(ROOT, FIG_DIR, scenario)
    os.makedirs(figdir, exist_ok=True)
    # Scenario folders normally hold one gamma (the scenario name carries it), so files are just
    # <kind>.<fmt>.  If several gammas share the folder, keep a g<gamma>_ prefix so they don't
    # overwrite each other.
    n_gammas = len(glob.glob(os.path.join(ROOT, RAW_DIR, glob.escape(scenario), "g*")))
    stem = "{kind}" if n_gammas <= 1 else f"g{gamma:g}_{{kind}}"
    out = os.path.join(figdir, f"{stem}.{args.format}")
    print()
    _run([sys.executable, "-m", "eq_model", "plot", dest, "--kind", "all",
          "--panel-width", str(args.panel_width), "--out", out])

    print(f"\nfigures in {os.path.relpath(figdir, ROOT)}/")
    print("\nonce every gamma is fetched, the multi-panel figure is:")
    raw = RAW_DIR.replace(os.sep, "/")
    figs = FIG_DIR.replace(os.sep, "/")
    print(f"  python -m eq_model plot {raw}/{scenario} --kind all "
          f"--panel-width {args.panel_width:g} --out {figs}/{scenario}/all.{args.format}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
