"""Save the figures of the executed notebooks as image files in reports/figures/.

The notebooks are executed on Kaggle and come back with their figures stored inside the notebook files. This
tool copies each figure out, unchanged, so that the report can show it.

Usage, from the project root:
    python tools/export_figures.py
"""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (notebook, id of the cell that draws the figure) -> file name in reports/figures/
FIGURES = {
    ("01_data_and_features.ipynb", "target-code"): "01_target.png",
    ("01_data_and_features.ipynb", "auction-code"): "01_auction_through_the_day.png",
    ("01_data_and_features.ipynb", "features-code"): "01_feature_rank_correlations.png",
    ("02_models_and_validation.ipynb", "final-code"): "02_gain_by_day.png",
    ("02_models_and_validation.ipynb", "alpha-code"): "02_alpha_checks.png",
    ("04_walk_forward_and_settings.ipynb", "summary-code"): "04_stage1_gains.png",
    ("05_feature_groups.ipynb", "weights-code"): "05_index_weights.png",
    ("05_feature_groups.ipynb", "summary-code"): "05_stage2_gains.png",
    ("06_together_seeds_and_centering.ipynb", "summary-code"): "06_stage3_gains.png",
    ("07_refitting.ipynb", "age-code"): "07_refit_by_block.png",
    ("08_final_check.ipynb", "score-code"): "08_gain_by_day.png",
    ("08_final_check.ipynb", "alpha-code"): "08_prediction_buckets.png",
}


def figure_of(notebook, cell_id):
    """The image bytes of the one figure that cell `cell_id` of `notebook` produced."""
    cells = json.loads((ROOT / "notebooks" / notebook).read_text(encoding="utf-8"))["cells"]
    cell = next(c for c in cells if c.get("id") == cell_id)
    images = [output["data"]["image/png"] for output in cell["outputs"] if "image/png" in output.get("data", {})]
    assert len(images) == 1, f"{notebook} / {cell_id}: expected one figure, found {len(images)}"
    return base64.b64decode(images[0])


if __name__ == "__main__":
    folder = ROOT / "reports" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for (notebook, cell_id), name in FIGURES.items():
        (folder / name).write_bytes(figure_of(notebook, cell_id))
        print("saved:", name)
