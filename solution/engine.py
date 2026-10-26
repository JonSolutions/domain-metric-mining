#!/usr/bin/env python3
"""Domain metric mining: self-contained request engine."""
import json, sys, math, hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit


def vec(r, man):
    v=np.asarray(r['embedding'] if isinstance(r,dict) else r, dtype=float)
    cols=man['columns'];scale=np.asarray(man['scale'],float);offset=np.asarray(man['offset'],float)
    return v[np.asarray(cols,int)]*scale+offset


def project(mat,cap):
    m=(mat+mat.T)*0.5
    e,v=np.linalg.eigh(m)
    e=np.maximum(e,0)
    if float(e.sum())>cap:
        s=np.sort(e)[::-1]
        rho=np.nonzero(s-(np.cumsum(s)-cap)/(np.arange(len(s))+1)>0)[0][-1]
        t=(np.cumsum(s)[rho]-cap)/(rho+1)
        e=np.maximum(e-t,0)
    return (v*e)@v.T


def align_domains(P):
    D={d['id']:d for d in P['domains']}
    maps={}; stats=[]; huber=float(P['config']['landmark_huber'])
    for did in sorted(D):
        d=D[did]; x=np.asarray([vec(t['wire'],d['manifest']) for t in d['landmarks']]); y=np.asarray([t['reference'] for t in d['landmarks']],float)
        w=np.ones(len(x)); R=None;shift=None
        for _ in range(int(P['config']['alignment_rounds'])):
            a=np.average(x,axis=0,weights=w); b=np.average(y,axis=0,weights=w)
            u,_,vt=np.linalg.svd(((x-a)*w[:,None]).T@(y-b),full_matrices=False)
            R=u@vt;shift=b-a@R
            res=np.linalg.norm(x@R+shift-y,axis=1)
            w=np.minimum(1.0,huber/np.maximum(res,1e-12))
        err=float(np.sqrt(np.mean(np.sum((x@R+shift-y)**2,axis=1))))
        maps[did]=(R,shift)
        stats.append({'domain':did,'rotation':R.tolist(),'shift':shift.tolist(),'landmark_rmse':err})
    return D,maps,stats


def prepare(P):
    D,maps,stats=align_domains(P)
    def unpack(records):
        out=[]
        for r in records:
            did=r['domain'];R,t=maps[did];x=vec(r,D[did]['manifest'])@R+t
            out.append((r,x))
        return out
    tr=unpack(P['train']);gl=unpack(P['gallery']);ca=unpack(P['calibration']);qu=unpack(P['queries'])
    return stats,tr,gl,ca,qu


def sqdist(a,b,M):
    diff=a-b
    return np.einsum('...i,ij,...j->...',diff,M,diff)


def triplet_rows(tr,gl,M):
    gm={r['id']:(r,x) for r,x in gl};sel=[];pos=[];neg=[];a_vec=[];a_ids=[]
    for a,ax in sorted(tr,key=lambda z:z[0]['id']):
        pp=gm[a['positive_id']][1]
        candidates={}
        for nid in a['negative_ids']:
            nr,nx=gm[nid]
            did=nr['domain']; dist=float(sqdist(ax,nx,M))
            key=(dist,nid)
            if did not in candidates or key<candidates[did][0]:candidates[did]=(key,nid,nx)
        for did in sorted(candidates):
            _,nid,nx=candidates[did]
            sel.append([a['id'],did,nid]); pos.append(ax-pp);neg.append(ax-nx);a_vec.append(ax);a_ids.append(a['id'])
    pos=np.asarray(pos);neg=np.asarray(neg)
    A=np.einsum('ni,nj->nij',pos,pos)-np.einsum('ni,nj->nij',neg,neg)
    return sel,A


def fit_metric(P,tr,gl):
    cfg=P['config'];dim=int(cfg['dim']);cap=float(cfg['trace_cap']);reg=float(cfg['ridge']);margin=float(cfg['margin']);rate=float(cfg['step_size'])
    M=np.eye(dim)*min(1.,cap/dim);prior=np.eye(dim)*min(1.,cap/dim)
    rounds=[];prev=None;selected=None
    for k in range(int(cfg['mining_rounds'])):
        selected,A=triplet_rows(tr,gl,M)
        switched=0 if prev is None else sum(x[2]!=y[2] for x,y in zip(selected,prev))
        prev=selected
        for _ in range(int(cfg['gradient_steps'])):
            z=margin+np.einsum('nij,ij->n',A,M)
            grad=np.einsum('n,nij->ij',expit(z),A)/len(A)+reg*(M-prior)
            M=project(M-rate*grad,cap)
        z=margin+np.einsum('nij,ij->n',A,M)
        loss=float(np.logaddexp(0,z).mean()+.5*reg*np.sum((M-prior)**2))
        eig=np.linalg.eigvalsh(M)
        raw='\n'.join('|'.join(x) for x in selected).encode()
        rounds.append({'round':k,'sha256':hashlib.sha256(raw).hexdigest(),'switches':switched,'loss':loss,'active_rank':int((eig>1e-7).sum())})
    eig=np.linalg.eigvalsh(M)
    return M,rounds,selected,loss,eig


def ranked(q,gl,M,rho,k):
    qid=q[0]['id'];did=q[0]['domain'];qx=q[1]
    gx=np.asarray([x for _,x in gl]); gg=[r for r,_ in gl]
    ds=sqdist(gx,qx,M)
    order=sorted(range(len(gl)),key=lambda i:(float(ds[i]),gg[i]['id']))
    best=order[0];g0=gx[best]
    rival=min(order[1:],key=lambda j:(float(ds[j]-ds[best]-2*rho*np.linalg.norm(M@(g0-gx[j]))),gg[j]['id']))
    margin=float(ds[rival]-ds[best]-2*rho*np.linalg.norm(M@(g0-gx[rival])))
    return {'id':qid,'domain':did,'top':[{'id':gg[i]['id'],'distance':float(ds[i])} for i in order[:k]],'top_id':gg[best]['id'],'rival_id':gg[rival]['id'],'margin':margin,'certified':bool(margin>0),'rho':float(rho)},order,ds


def reports(P,top_k=None,query_ids=None,rho_override=None):
    cfg=P['config'];top_k=cfg['top_k'] if top_k is None else int(top_k)
    assert 1<=top_k<=len(P['gallery'])
    stats,tr,gl,ca,qu=prepare(P)
    M,rounds,selected,loss,eig=fit_metric(P,tr,gl)
    model={'alignment':stats,'metric':M.tolist(),'spectrum':eig.tolist(),'loss':loss,'trace':float(np.trace(M)),'active_rank':int((eig>1e-7).sum())}
    mining={'rounds':rounds,'final_negative_ids':selected}
    # Domain-wise conformal quantiles are computed with known calibration labels only.
    groups={d['id']:[] for d in P['domains']};gd={r['id']:r for r,_ in gl}
    for q in ca:
        _,_,ds=ranked(q,gl,M,0.,1)
        indices=[i for i,(g,_) in enumerate(gl) if g['label']==q[0]['label']]
        groups[q[0]['domain']].append(float(min(ds[i] for i in indices)))
    conf=[];alpha=float(cfg['alpha']);thresholds={}
    for did in sorted(groups):
        scores=sorted(groups[did]);n=len(scores)
        idx=min(n-1,max(0,int(math.ceil((n+1)*(1-alpha)))-1))
        th=float(scores[idx]);thresholds[did]=th
        conf.append({'domain':did,'count':n,'threshold':th,'rank_index':idx,'empirical_coverage':float(sum(x<=th+1e-12 for x in scores)/n)})
    calibration={'alpha':alpha,'by_domain':conf}
    selectedq=sorted(qu,key=lambda x:x[0]['id']) if query_ids is None else [next(x for x in qu if x[0]['id']==qid) for qid in query_ids]
    certificates=[];retrieval=[]
    for q in selectedq:
        rho=(float(cfg['rho_by_domain'][q[0]['domain']]) if rho_override is None else float(rho_override))
        cert,order,ds=ranked(q,gl,M,rho,top_k)
        certificates.append({k:cert[k] for k in ('id','top_id','rival_id','margin','certified','rho')})
        pset=[gl[i][0]['id'] for i in order if float(ds[i])<=thresholds[q[0]['domain']]+1e-12]
        retrieval.append({'id':q[0]['id'],'domain':q[0]['domain'],'top':cert['top'],'prediction_set':pset,'abstain':bool(not cert['certified'] or cert['top_id'] not in pset)})
    digest=hashlib.sha256('\n'.join('|'.join(x) for x in selected).encode()).hexdigest()
    audit={'train_rows':len(tr),'gallery_rows':len(gl),'calibration_rows':len(ca),'query_rows':len(qu),'domains':sorted(x['id'] for x in P['domains']),'dim':int(cfg['dim']),'classes':int(cfg['classes']),'rank':model['active_rank'],'mined_pairs':len(selected),'digest':digest}
    return {'model':model,'mining':mining,'calibration':calibration,'certificates':{'items':certificates},'retrieval':{'queries':retrieval,'top_k':top_k},'audit':audit}


def dispatch(req):
    P=req.get('problem')
    if P is None:P=json.loads(Path(req.get('problem_path','/app/data/problem.json')).read_text())
    op=req.get('op','run');r=reports(P,req.get('top_k'),req.get('query_ids'),req.get('rho_override'))
    if op=='run':return r
    projection={'fit':['model','mining'],'calibrate':['calibration'],'certify':['certificates'],'rank':['retrieval'],'audit':['audit']}
    if op not in projection:raise ValueError('unknown op '+str(op))
    return {k:r[k] for k in projection[op]}


def build():
    P=json.loads(Path('/app/data/problem.json').read_text());out=Path('/app/output');out.mkdir(parents=True,exist_ok=True)
    r=reports(P)
    for k,v in r.items():(out/(k+'.json')).write_text(json.dumps(v,sort_keys=True,separators=(',',':'))+'\n')

if __name__=='__main__':
    if '--build' in sys.argv:build()
    else:
        inp=sys.stdin.read();print(json.dumps(dispatch(json.loads(inp)),sort_keys=True,separators=(',',':')))
