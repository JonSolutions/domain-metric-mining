"""Separate checker for domain metric mining. Never imports the submitted engine.

Uses SciPy SVD/eigensolvers and plain per-triplet vector loops rather than the
reference's batched tensor contractions. This is a second implementation of
specified deterministic updates, not an independent statistical definition.
"""
import hashlib, math
import numpy as np
from scipy import linalg
from scipy.special import expit


def decode(x,manifest):
    y=np.empty(len(x),float)
    for j,col in enumerate(manifest['columns']):y[j]=float(x[col])*manifest['scale'][j]+manifest['offset'][j]
    return y


def project(B,T):
    lam,U=linalg.eigh((B+B.T)/2,driver='evr',check_finite=True)
    lam=np.maximum(lam,0.)
    if sum(lam)>T:
        lo,hi=0.,float(max(lam))
        for _ in range(85):
            mid=(lo+hi)/2
            if sum(np.maximum(lam-mid,0))>T:lo=mid
            else:hi=mid
        lam=np.maximum(lam-(lo+hi)/2,0.)
    return (U*lam)@U.T


def alignment(P):
    cfg=P['config'];h=cfg['landmark_huber'];ans={};stats=[]
    for d in sorted(P['domains'],key=lambda z:z['id']):
        man=d['manifest'];X=np.array([decode(x['wire'],man) for x in d['landmarks']]);Y=np.array([x['reference'] for x in d['landmarks']]);w=np.ones(len(X))
        for _ in range(cfg['alignment_rounds']):
            a=(w[:,None]*X).sum(axis=0)/w.sum();b=(w[:,None]*Y).sum(axis=0)/w.sum()
            U,_,V=linalg.svd(((X-a)*w[:,None]).T@(Y-b),full_matrices=False)
            R=U@V;shift=b-a@R
            errs=linalg.norm(X@R+shift-Y,axis=1);w=np.minimum(1.,h/np.maximum(1e-12,errs))
        rms=float(np.sqrt(np.mean(np.sum((X@R+shift-Y)**2,axis=1))))
        ans[d['id']]=(man,R,shift)
        stats.append(dict(domain=d['id'],rotation=R.tolist(),shift=shift.tolist(),landmark_rmse=rms))
    return ans,stats


def material(P,al):
    def trans(records):
        out={}
        for r in records:
            man,R,b=al[r['domain']]
            out[r['id']]=(r,decode(r['embedding'],man)@R+b)
        return out
    return [trans(P[x]) for x in ['train','gallery','calibration','queries']]


def val(x,y,M):
    delta=x-y
    return float(delta @ M @ delta)


def mine(tr,gl,M):
    tuples=[];diffs=[]
    for aid in sorted(tr):
        a,x=tr[aid];p=gl[a['positive_id']][1]
        chosen={}
        for cid in a['negative_ids']:
            row,y=gl[cid];did=row['domain'];key=(val(x,y,M),cid)
            if did not in chosen or key<chosen[did][0]:chosen[did]=(key,cid,y)
        for did in sorted(chosen):
            _,nid,n=chosen[did];u=x-p;v=x-n
            diffs.append(np.outer(u,u)-np.outer(v,v))
            tuples.append([aid,did,nid])
    return tuples,diffs


def fit(P,tr,gl):
    cfg=P['config'];n=cfg['dim'];cap=cfg['trace_cap'];lr=cfg['step_size'];lam=cfg['ridge'];margin=cfg['margin'];prior=np.eye(n)*min(1.,cap/n);M=prior.copy();rounds=[];previous=[]
    for r in range(cfg['mining_rounds']):
        chosen,A=mine(tr,gl,M);switch=0 if r==0 else sum(a[2]!=b[2] for a,b in zip(chosen,previous));previous=chosen
        for _ in range(cfg['gradient_steps']):
            G=lam*(M-prior)
            for D in A:G+=float(expit(margin+np.sum(D*M)))*D/len(A)
            M=project(M-lr*G,cap)
        loss=np.mean([np.logaddexp(0,margin+np.sum(D*M)) for D in A])+.5*lam*np.sum((M-prior)**2)
        sig=hashlib.sha256('\n'.join('|'.join(x) for x in chosen).encode()).hexdigest()
        ev=linalg.eigvalsh(M)
        rounds.append(dict(round=r,sha256=sig,switches=switch,loss=float(loss),active_rank=int((ev>1e-7).sum())))
    return M,rounds,chosen,float(loss),linalg.eigvalsh(M)


def rank_one(q,gl,M,rho,k):
    qr,x=q;rank=sorted(gl,key=lambda name:(val(x,gl[name][1],M),name))
    best=rank[0];d0=val(x,gl[best][1],M)
    gap=[]
    for cid in rank[1:]:
        d=val(x,gl[cid][1],M)
        change=2*rho*linalg.norm(M@(gl[best][1]-gl[cid][1]))
        gap.append((float(d-d0-change),cid))
    cert,rival=min(gap)
    dist={cid:val(x,gl[cid][1],M) for cid in rank}
    return rank,dist,best,rival,cert,[{'id':cid,'distance':dist[cid]} for cid in rank[:k]]


def calculate(P,top_k=None,query_ids=None,rho_override=None):
    cfg=P['config'];k=cfg['top_k'] if top_k is None else top_k;al,stat=alignment(P);tr,gl,cal,queries=material(P,al)
    M,rounds,chosen,loss,eig=fit(P,tr,gl)
    mod={'alignment':stat,'metric':M.tolist(),'spectrum':eig.tolist(),'loss':loss,'trace':float(np.trace(M)),'active_rank':int((eig>1e-7).sum())}
    scores={d['id']:[] for d in P['domains']}
    for item in cal.values():
        row,x=item;matching=[cid for cid,g in gl.items() if g[0]['label']==row['label']]
        scores[row['domain']].append(min(val(x,gl[cid][1],M) for cid in matching))
    conf=[];th={};alpha=cfg['alpha']
    for did in sorted(scores):
        a=sorted(scores[did]);n=len(a);j=min(n-1,max(0,math.ceil((n+1)*(1-alpha))-1));threshold=a[j];th[did]=threshold
        conf.append(dict(domain=did,count=n,threshold=float(threshold),rank_index=j,empirical_coverage=sum(x<=threshold+1e-12 for x in a)/n))
    sequence=sorted(queries) if query_ids is None else query_ids
    certificates=[];retrieval=[]
    for name in sequence:
        q=queries[name];did=q[0]['domain'];rho=cfg['rho_by_domain'][did] if rho_override is None else rho_override
        ordered,dist,best,rival,margin,top=rank_one(q,gl,M,rho,k)
        certificates.append(dict(id=name,top_id=best,rival_id=rival,margin=margin,certified=bool(margin>0),rho=float(rho)))
        pred=[x for x in ordered if dist[x]<=th[did]+1e-12]
        retrieval.append(dict(id=name,domain=did,top=top,prediction_set=pred,abstain=bool(margin<=0 or best not in pred)))
    digest=hashlib.sha256('\n'.join('|'.join(x) for x in chosen).encode()).hexdigest()
    return {'model':mod,'mining':{'rounds':rounds,'final_negative_ids':chosen},'calibration':{'alpha':alpha,'by_domain':conf},'certificates':{'items':certificates},'retrieval':{'queries':retrieval,'top_k':k},'audit':{'train_rows':len(tr),'gallery_rows':len(gl),'calibration_rows':len(cal),'query_rows':len(queries),'domains':sorted(al),'dim':cfg['dim'],'classes':cfg['classes'],'rank':mod['active_rank'],'mined_pairs':len(chosen),'digest':digest}}
