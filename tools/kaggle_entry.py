"""Send an entry notebook to Kaggle, submit it and read the score.

The competition accepts entries only as Kaggle notebooks. Kaggle runs the notebook once on a small example
(the run started by `push`), and again on its hidden test data once the notebook is submitted.

Usage, from the project root:
    python tools/kaggle_entry.py push                 # upload and run on the example data (private notebook)
    python tools/kaggle_entry.py push --public        # the same, as a notebook that everyone can see
    python tools/kaggle_entry.py push --rehearsal     # a dry run of an entry's refitting code (never submitted)
    python tools/kaggle_entry.py status
    python tools/kaggle_entry.py fetch <folder>       # download the last run's log and output files
    python tools/kaggle_entry.py submit <version> "<message>"
    python tools/kaggle_entry.py scores               # the account's entries with their scores

Without an option the entry is version 1's (notebooks/03_kaggle_entry.ipynb). With `--version2` every command
works on the entry of version 2 instead (notebooks/*_kaggle_entry_version_2.ipynb), which is a separate
notebook on Kaggle.

`push --rehearsal` uploads a copy of the entry with `REHEARSAL = True`. An entry that fits its model again as
test days arrive has this switch: the copy holds back the last three training days and meets them as new days
on the example data, so the refitting code runs where we can read its output. The file in `notebooks/` is not
changed, and the entry that is submitted is a later push without the option.

Needs the Kaggle command-line tool, logged in with `kaggle auth login`.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION2 = "--version2" in sys.argv
if VERSION2:
    sys.argv.remove("--version2")
# (folder for the generated files, name on Kaggle, title on Kaggle, notebook in notebooks/)
WORK, SLUG, TITLE, NOTEBOOK = ((ROOT / "kaggle" / "entry2", "optiver-close-entry-version-2", "Optiver Close Entry Version 2", "*_kaggle_entry_version_2.ipynb")
                               if VERSION2 else
                               (ROOT / "kaggle" / "entry", "optiver-close-entry", "Optiver Close Entry", "03_kaggle_entry.ipynb"))
COMPETITION = "optiver-trading-at-the-close"
# The software environment of the competition's own demo notebook: its scoring module needs Python 3.10
DOCKER_IMAGE = "gcr.io/kaggle-images/python@sha256:e81148ce8405a2047cf7db685a7f46009dfb9e5f4d417458d75b7ea6d4d37671"


def kaggle(*args):
    """Run the Kaggle command-line tool from this project's environment and return what it printed."""
    result = subprocess.run([str(ROOT / ".venv" / "bin" / "kaggle"), *args], capture_output=True, text=True)
    return (result.stdout + result.stderr).strip()


def kernel_id():
    """`<kaggle username>/<slug>` of the entry notebook on Kaggle."""
    for line in kaggle("config", "view").splitlines():
        if line.strip().startswith("- username:"):
            return f"{line.split(':', 1)[1].strip()}/{SLUG}"
    raise SystemExit("Not logged in to Kaggle: run `kaggle auth login` first.")


def push(public=False, rehearsal=False):
    """Upload the entry notebook to Kaggle and start its run on the example data. The notebook is private
    unless `public` is set. With `rehearsal` the uploaded copy has `REHEARSAL = True`."""
    WORK.mkdir(parents=True, exist_ok=True)
    (notebook,) = (ROOT / "notebooks").glob(NOTEBOOK)        # exactly one file has this name
    shutil.copyfile(notebook, WORK / "entry.ipynb")
    if rehearsal:
        text = (WORK / "entry.ipynb").read_text(encoding="utf-8")
        line = json.dumps("REHEARSAL = False\n")              # the line as the notebook file stores it
        assert text.count(line) == 1, "this entry has no rehearsal switch"
        (WORK / "entry.ipynb").write_text(text.replace(line, json.dumps("REHEARSAL = True\n")), encoding="utf-8")
    settings = {
        "id": kernel_id(), "title": TITLE, "code_file": "entry.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": "false" if public else "true",
        "enable_gpu": "false", "enable_tpu": "false",
        "enable_internet": "false", "dataset_sources": [], "competition_sources": [COMPETITION],
        "kernel_sources": [], "model_sources": [], "docker_image": DOCKER_IMAGE,
    }
    (WORK / "kernel-metadata.json").write_text(json.dumps(settings, indent=2))
    print(kaggle("kernels", "push", "-p", str(WORK)).splitlines()[0].split("  ")[0])


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "push":
        assert not ("--public" in sys.argv[2:] and "--rehearsal" in sys.argv[2:]), "a rehearsal is never public"
        push(public="--public" in sys.argv[2:], rehearsal="--rehearsal" in sys.argv[2:])
    elif command == "status":
        print(kaggle("kernels", "status", kernel_id()).split('"')[-2])
    elif command == "fetch":
        print(kaggle("kernels", "output", kernel_id(), "-p", sys.argv[2]))
    elif command == "submit":
        print(kaggle("competitions", "submit", COMPETITION, "-k", kernel_id(), "-f", "submission.csv", "-v", sys.argv[2], "-m", sys.argv[3]))
    elif command == "scores":
        print(kaggle("competitions", "submissions", COMPETITION))
    else:
        raise SystemExit(__doc__)
