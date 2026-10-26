import json,sys,numpy as np
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'solution'))
import engine as E
out={}
for label,p in [('public',root/'environment/data/problem.json'),('hidden',root/'tests/hidden/problem.json')]:
 P=json.loads(p.read_text());res=E.reports(P)
 stats,tr,gl,cal,qu=E.prepare(P);M=np.array(res['model']['metric']);I=np.eye(P['config']['dim']);Q=sorted(qu,key=lambda x:x[0]['id']);gmat=np.array([x for _,x in gl]);ids=[x['id'] for x,_ in gl]
 differences=0;worst_not_runner=0;uncertified_naive=0
 for qr,x in Q:
  dif=x-gmat;dmetric=np.einsum('ni,ij,nj->n',dif,M,dif);deuc=np.sum(dif*dif,axis=1)
  o1=sorted(range(len(gl)),key=lambda i:(float(dmetric[i]),ids[i]));o2=sorted(range(len(gl)),key=lambda i:(float(deuc[i]),ids[i]))
  differences+=(ids[o1[0]]!=ids[o2[0]])
  rho=P['config']['rho_by_domain'][qr['domain']];best=o1[0]
  cert=[(float(dmetric[j]-dmetric[best]-2*rho*np.linalg.norm(M@(gmat[best]-gmat[j]))),ids[j]) for j in o1[1:]]
  rival=min(cert)[1]
  worst_not_runner+=(rival!=ids[o1[1]])
  uncertified_naive+=min(cert)[0]<=0
 alternative=P.copy();alternative['config']=dict(P['config']);alternative['config']['mining_rounds']=1
 one=E.reports(alternative)
 out[label]={
   'dimension':P['config']['dim'], 'domains':len(P['domains']),
   'learned_active_rank':res['model']['active_rank'],
   'hard_negative_changes_per_round':[z['switches'] for z in res['mining']['rounds']],
   'query_top1_changes_using_euclidean':differences,
   'query_count':len(Q),
   'worst_certificate_rival_differs_from_ordinary_runner_up':worst_not_runner,
   'uncertified_queries_at_published_radius':uncertified_naive,
   'one_round_metric_max_entry_difference':float(np.max(np.abs(np.array(one['model']['metric'])-M))),
   'one_round_mining_digest_differs':one['audit']['digest']!=res['audit']['digest']}
(root/'authoring/evidence/shortcut-probes.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
print(json.dumps(out,indent=2))
