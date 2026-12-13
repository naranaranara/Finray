"""Dataset splits and grasp decisions shared by the runner and scorer."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"
DATA = Path(os.environ.get("FINRAY_DATA", ROOT / "data" / "finray_sofa_settled_floor_v2"))


def load_protocol(path):
    data = json.loads(path.read_bytes())
    if data.get("object_class") != "rigid_cup" or "cases" not in data:
        return data
    split = data["split"]
    expected = {"train": 40, "validation": 6, "test": 18}
    if {k: len(v) for k, v in split.items()} != expected or split != data["planned_split"]:
        raise ValueError("Expected the complete frozen 40/6/18 cup split")
    records = {r["condition_id"]: r for r in data["cases"]}
    groups = {}
    seen = set()
    for part, ids in split.items():
        for cid in ids:
            row = records[cid]
            if (cid in seen or row["split"] != part or row["object_surface"]["kind"] != "cup"
                    or groups.setdefault(row["object_group"], part) != part):
                raise ValueError(f"Invalid cup split for {cid}")
            seen.add(cid)
    if seen != records.keys() or len(data["cases"]) != len(seen):
        raise ValueError("Cup case records do not match the split")
    return dict(train_ids=split["train"], validation_ids=split["validation"], object_class="rigid_cup")


def grasp_criteria(case_dir):
    meta = case_dir / "source_metadata"
    common = json.loads((meta / "common_config.json").read_bytes())
    if "classification_criteria" in common:
        return common["classification_criteria"]
    return json.loads((meta / "config.json").read_bytes())["scenario"]["decision"]
