#!/usr/bin/env python3
"""Deterministic multi-domain retrieval fixtures. All people/items are synthetic."""
import json, numpy as np, sys
from pathlib import Path


def build(seed,nd,dim,cls,gper,tper,cper,qper,rounds,steps):
    rng=np.random.default_rng(seed)
    centers=rng.normal(0,1.65,(cls,dim))
    # Anisotropic class overlap: early coordinates partially diagnostic, later coordinates nuisance.
    centers[:,dim//2:]*=.28
    domain=[]; transforms={}
    for d in range(nd):
        did='dom_%02d'%d
        q,_=np.linalg.qr(rng.normal(size=(dim,dim)))
        shift=rng.normal(0,.4,dim)
        order=rng.permutation(dim).tolist(); scale=rng.uniform(.4,2.0,dim);offset=rng.normal(0,.35,dim)
        man={'columns':order,'scale':np.round(scale,9).tolist(),'offset':np.round(offset,9).tolist()}
        transforms[did]=(q,shift,man)
        landmarks=[]
        for j in range(3*dim+8):
            canonical=rng.normal(0,1.3,dim)
            wire=canonical@q.T+shift+rng.normal(0,.008,dim)
            if j%11==0:wire+=rng.normal(0,1.6,dim)
            landmarks.append({'wire':encode(wire,man),'reference':np.round(canonical,9).tolist()})
        domain.append({'id':did,'manifest':man,'landmarks':landmarks})
    gallery=[];train=[];cal=[];queries=[]
    for d in range(nd):
        did='dom_%02d'%d;q,shift,man=transforms[did]
        def record(tag,c,j,noise):
            base=centers[c]+rng.normal(0,noise,dim)
            # Distorted high-nuisance coordinates vary strongly between domains.
            base[dim//2:]+=rng.normal(0,.16,dim-dim//2)
            wire=base@q.T+shift
            return {'id':f'{tag}_{did}_{c:02d}_{j:03d}','domain':did,'label':c,'embedding':encode(wire,man)}
        for c in range(cls):
            for j in range(gper):gallery.append(record('g',c,j,.74))
            for j in range(tper):train.append(record('t',c,j,.81))
            for j in range(cper):cal.append(record('c',c,j,1.03))
            for j in range(qper):queries.append(record('q',c,j,1.0))
    byclass={c:[g for g in gallery if g['label']==c] for c in range(cls)}
    for a in train:
        pp=[g for g in byclass[a['label']] if g['domain']!=a['domain']]
        if not pp:pp=byclass[a['label']]
        a['positive_id']=pp[int(rng.integers(len(pp)))]['id']
        pool=[]
        for d in range(nd):
            # Mine from all other classes at each domain; the candidate pool is only a shortlist.
            candidates=[g for g in gallery if g['label']!=a['label'] and g['domain']=='dom_%02d'%d]
            inds=rng.choice(len(candidates),size=min(5,len(candidates)),replace=False)
            pool.extend(candidates[int(i)]['id'] for i in inds)
        rng.shuffle(pool);a['negative_ids']=pool
    config={'dim':dim,'classes':cls,'landmark_huber':.18,'alignment_rounds':5,'mining_rounds':rounds,'gradient_steps':steps,'step_size':.18,'trace_cap':dim*(.47 if nd==4 else .28),'ridge':.013,'margin':1.1,'alpha':.12,'top_k':5,'rho_by_domain':{'dom_%02d'%d:round(.032+.008*(d%3),6) for d in range(nd)}}
    return {'version':1,'domains':domain,'config':config,'train':train,'gallery':gallery,'calibration':cal,'queries':queries}


def encode(wire,man):
    dim=len(wire);v=np.empty(dim)
    for j in range(dim):
        v[man['columns'][j]]=(wire[j]-man['offset'][j])/man['scale'][j]
    return np.round(v,9).tolist()


def main(root):
    root=Path(root); pub=build(731927,4,10,6,15,20,7,5,5,26)
    hid=build(714299,5,14,7,18,27,7,5,6,30)
    (root/'environment/data').mkdir(parents=True,exist_ok=True)
    (root/'tests/hidden').mkdir(parents=True,exist_ok=True)
    for path,obj in ((root/'environment/data/problem.json',pub),(root/'tests/hidden/problem.json',hid),(root/'tests/public_problem.json',pub)):
        path.write_text(json.dumps(obj,separators=(',',':'),sort_keys=True)+'\n')
    return pub,hid

if __name__=='__main__':main(sys.argv[1])
