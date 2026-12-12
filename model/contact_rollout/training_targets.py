from dataclasses import fields, replace
from pathlib import Path
import json
import torch
import training

@torch.no_grad()
def prepare_targets(out,model,norm,conf,cases,queries):
    windows=json.loads(Path(__file__).with_name("windows.json").read_bytes())
    dest=out/"targets"
    dest.mkdir(exist_ok=True)
    for cid,q in queries.items():
        case=cases[cid]
        case.references.host=None
        selected=[w for w in windows if w["cid"]==cid]
        indices=sorted({i for w in selected for i in range(w["start"]-2,w["start"]+w["length"]-1)})
        ends={w["start"]+w["length"]-1 for w in selected}
        q.capture_contact_patches=True
        cache={}
        targets={}
        for i in indices:
            point=q.predict(model,norm,i)
            projected=q.projection_state=="projected"
            item={"projected":projected}
            if projected:
                item.update(center=(point.q[q.sphere].double().mean(0)-point.object_rotation@q.cloud_offset).cpu().numpy(),
                            rotation=(point.object_rotation@q.rest_rotation).cpu().numpy(),
                            force=q.last_forces.cpu().numpy())
                for j,(side,patch) in enumerate(zip(("left","right"),q.last_contact_patches)):
                    first=int(torch.where(q.problem.body_id==j)[0][0])
                    v=case.metadata["arrays"].geometry[side+"_surface_indices"]
                    material=v[q.fingers[j]["obs"].cpu().numpy()-first]
                    item[side]=(material[patch.nodes.cpu().numpy()],patch.weights.cpu().numpy())
            cache[i+1]=item
            if i+1 in ends:
                sup=training.prepare_endpoint(case,norm,i,conf)
                pairs=sup.pairs
                if pairs is not None:
                    pairs=replace(pairs,**{f.name:getattr(pairs,f.name).cpu() for f in fields(pairs)})
                targets[i+1]=replace(sup,pairs=pairs,**{f.name:getattr(sup,f.name).cpu() for f in fields(sup) if f.name!="pairs"})
        assert set(targets)==ends
        torch.save(dict(cache=cache,targets=targets,weights=[conf[k] for k in ("lambda_position","lambda_prg","closing_weight")]),dest/(cid+".pt"))
        print(cid,len(cache),sum(x["projected"] for x in cache.values()),flush=True)
