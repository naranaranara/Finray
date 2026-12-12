"""Fit the one-step and rollout contact GNN from a matched 4,200-update base."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/"src"))
from contact_rollout.records import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=(11,23,47))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--surface-dir", required=True, type=Path)
    parser.add_argument("--quadratic-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not torch.cuda.is_available() or args.workers<1:
        parser.error("Training requires CUDA and a positive number of preparation workers")
    os.environ["FINRAY_DATA"] = str(args.data.resolve())
    import base
    from decoder import make_queries
    from run import load_tables
    from contact_rollout.fit_local import fit_local
    from contact_rollout.fit_windows import fit_windows
    from contact_rollout.training_targets import prepare_targets
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    ckpt = ROOT/"checkpoints/contact_rollout"/f"seed_{args.seed}"
    for name in ("update_004200.pt","update_004200.json"):
        shutil.copyfile(ckpt/name,out/name)
    (out/"records").mkdir()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(partial(prepare,out=out,data=base.DATA/"cases"),base.SPLITS["train_ids"]))
    fit_local(args.seed,out/"update_004200.pt",out)
    model,norm,payload,_ = base.restore(out,4200,"cuda:0")
    model.eval()
    cases,_ = base.load_cases("train","cuda:0")
    tables = load_tables("cuda:0",args.surface_dir,args.quadratic_dir)
    queries = make_queries(cases,norm,tables,args.quadratic_dir)
    for q in queries.values():
        q.set_sag_profile(payload["resolved_config"]["sag_profile"])
    prepare_targets(out,model,norm,payload["resolved_config"],cases,queries)
    del queries,q,tables,cases,model,norm
    torch.cuda.empty_cache()
    fit_windows(args.seed,out)
    digests = {name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ("update_004200.pt","contact.pt")}
    (out/"manifest.json").write_text(json.dumps(dict(seed=args.seed,sha256=digests),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
