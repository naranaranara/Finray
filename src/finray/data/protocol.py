"""Dataset splits and grasp decisions shared by the runner and scorer."""
from hashlib import sha256
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = ROOT / "configs"
SPHERE_CONFIG = CONFIG_DIR / "sphere"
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


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


SPLITS = read(SPHERE_CONFIG / "protocol.json")
PI_SHA256 = "720a69b51af2524de3dc378623b575c30301c8701dac17c030d62e3868ae29be"


def pi_table():
    path = SPHERE_CONFIG / "pi_values.json"
    assert sha256(path.read_bytes()).hexdigest() == PI_SHA256
    return {row["case"]: row for row in json.loads(path.read_text(encoding="utf-8"))["rows"]}


def release_config(settings):
    """One checkpoint schedule per dataset, shared by all three seeds."""
    if settings.get("object_class") == "rigid_cup":
        return read(CONFIG_DIR / "cup.json")
    return read(SPHERE_CONFIG / "release.json")


def prediction_record(folder):
    """Locate the current completion record or an archived rollout record."""
    current = folder / "prediction.json"
    legacy = folder / "rollout.json"
    return legacy if not current.exists() and legacy.exists() else current
