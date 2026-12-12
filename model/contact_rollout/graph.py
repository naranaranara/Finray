"""Local 49-node contact graph and displacement readout."""
import numpy as np
import torch
from torch import nn


class ContactGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(11,24),nn.SiLU())
        self.message = nn.Sequential(nn.Linear(48,24),nn.SiLU())
        self.hidden = nn.Sequential(nn.Linear(48,24),nn.SiLU())
        self.output = nn.Linear(29,3)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x, adj, motion):
        h = self.input(x)
        h = h+self.message(torch.cat((h,adj@h-h),-1))
        near = torch.softmax(-12*x[:,3],dim=0)@h
        pooled = self.hidden(torch.cat((h.mean(0),near)))
        return 2*torch.exp(-motion[0].abs())*self.output(torch.cat((pooled,motion))).tanh()


def setup_finger(finger, ref, side):
    finger.skin = ref[side+"_surface_indices"] if side+"_surface_indices" in ref else np.unique(finger.faces)
    finger.skin = np.setdiff1d(finger.skin,ref[side+"_constrained_indices"])
    edge = np.concatenate((finger.faces[:,[0,1]],finger.faces[:,[1,2]],finger.faces[:,[2,0]]))
    edge = np.unique(np.concatenate((edge,edge[:,::-1])),axis=0)
    counts = np.bincount(edge[:,0],minlength=len(finger.rest))
    starts = np.cumsum(counts)-counts
    finger.neighbors = np.full((len(counts),counts.max()),-1,int)
    finger.neighbors[edge[:,0],np.arange(len(edge))-starts[edge[:,0]]] = edge[:,1]


def graph_input(case, i, j, hit, finger, x, old, points, travel, row):
    at = points[hit.sample]
    distance = np.sum((old[finger.skin]-(at-travel[hit.sample]))**2,axis=1)
    tied = np.flatnonzero(distance<=np.partition(distance,48)[48])
    roi = finger.skin[tied[np.argsort(distance[tied],kind="stable")[:49]]]
    index = np.full(len(x)+1,-1,int)
    index[roi] = np.arange(len(roi))
    neighbors = index[finger.neighbors[roi]]
    source, slot = np.nonzero(neighbors>=0)
    adj = np.zeros((49,49),np.float32)
    adj[source,neighbors[source,slot]]=1
    adj /= np.maximum(adj.sum(axis=1,keepdims=True),1)
    # The collision samples may have an offset from the center of mass.
    free_center = case.center+.01*case.twist[:3]
    delta = x[roi]-free_center
    length = np.linalg.norm(delta,axis=1)
    normal = delta/length[:,None]
    gap = length-case.c["ctrl"][i,18]
    sign = np.array([1.,1.,(-1.,1.)[j]])
    cmd = case.c["ctrl"][i,9+3*j:12+3*j]
    features = np.column_stack(((x[roi]-cmd)*50*sign,gap*1000,normal*sign,
                                -gap[:,None]*normal*1000*sign,np.full(49,sign[-1])))
    relative = travel[hit.sample]-hit.w@(x[hit.nodes]-old[hit.nodes])
    motion = np.r_[(hit.gap-50e-6)/20e-6,(row[0][:,:3]@relative)/20e-6,case.c["ctrl"][i,19]*1000]
    motion[1:] = np.clip(motion[1:],-10,10)
    return roi,features.astype("f"),adj,motion.astype("f")


def inputs(case,i,rows,hits,fingers,free,old,points,travel):
    return [graph_input(case,i,j,h,fingers[j],free[j],old[j],points,travel,rows[r])
            for r,j,h in hits]


def adjusted(rows, finger_rows, delta_um):
    out = list(rows)
    for idx, delta in zip(finger_rows,delta_um):
        jac,v,comp,mu = rows[idx]
        out[idx]=(jac,v+delta*1e-4,comp,mu)  # micrometres / 10 ms to m/s
    return out


def predictor(net):
    def update(c,i,rows,hits,fingers,free,old,points,travel):
        graphs=inputs(c,i,rows,hits,fingers,free,old,points,travel)
        delta=[net(*(torch.from_numpy(a) for a in g[1:])).numpy() for g in graphs]
        return adjusted(rows,[r for r,_,_ in hits],delta)
    return update
