"""Freeze Pi predictions for the six new finger-friction conditions before any of them is read.

d29 / 1.0 g, closures c03 and c04, finger mu 0.25 / 0.4 / 0.75, floor mu unchanged.
F_n comes from the frozen table (geometry, squeeze, contact distance only; independent of mu and mass).
"""

import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / "finray_direct_pgr_pi_prior" / "pi_values.json"
SHA = "720a69b51af2524de3dc378623b575c30301c8701dac17c030d62e3868ae29be"

raw = SRC.read_bytes()
assert hashlib.sha256(raw).hexdigest() == SHA
table = json.loads(raw)
rows = {r["case"]: r for r in table["rows"]}
g = table["gravity_m_s2"]
out = []
for closure in ("c03", "c04"):
    base = rows[f"d29_m100_{closure}"]
    for mu in (0.25, 0.4, 0.75):
        pi = 2 * mu * base["normal_force_mN"] * 1e-3 / (base["mass_g"] * 1e-3 * g)
        out.append(dict(condition=f"d29_m100_{closure}_mu{mu}", closure=closure, diameter_mm=29.0, mass_g=1.0,
                        finger_mu=mu, floor_mu="unchanged", squeeze_mm=base["squeeze_mm"],
                        normal_force_mN=base["normal_force_mN"], pi=round(pi, 4), gate=int(pi >= 1.0),
                        predicted="success" if pi >= 1.0 else "failure", near_threshold=abs(pi - 1.0) < 0.2,
                        paired_train_case=f"d29_m100_{closure} (mu 0.5, Pi {base['pi']:.4f})"))
report = dict(
    status="Frozen 2026-11-30 before any of the six new SOFA conditions exists locally or any outcome is read.",
    source=str(SRC), pi_values_sha256=SHA,
    formula=f"Pi = 2 mu F_n / (m g), g = {g}; gate = Pi >= 1; no re-tuning after outcomes.",
    import_check=("On import, each new case must match its paired d29_m100_cXX reference, command and geometry "
                  "hashes except the finger friction coefficient; otherwise recompute F_n with the frozen "
                  "pi_freeze.py procedure before reading outcomes."),
    use=("Independent mu-generalization test only: not used for training, normalization, checkpoint or budget "
         "selection. Frozen models are evaluated once."),
    rows=out)
with (OUT / "pi_predictions.json").open("x", encoding="utf8") as stream:
    stream.write(json.dumps(report, indent=2) + "\n")
for r in out:
    print(r["condition"], r["pi"], r["predicted"], "NEAR" if r["near_threshold"] else "")
