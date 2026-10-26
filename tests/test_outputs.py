"""Isolated dynamic grading. The module never imports the submitted engine."""
import os,sys,json,copy,time,math,signal,subprocess,tempfile
from pathlib import Path
import pytest
import numpy as np
import independent as I
HERE=Path('/tests');OUT=Path('/app/output');ENGINE=Path('/opt/agent-submission/engine.py');WORK=Path('/tmp/domainmetric-agent');IO=Path('/run/verifier-io');UID=10001;GID=10001
ART=['engine.py','model.json','mining.json','calibration.json','certificates.json','retrieval.json','audit.json']
P=json.loads((HERE/'public_problem.json').read_text())
H=json.loads((HERE/'hidden/problem.json').read_text())
EXPECTED=None
GOLD=None

def expected():
 global EXPECTED
 if EXPECTED is None:EXPECTED=I.calculate(P)
 return EXPECTED

def golden():
 global GOLD
 if GOLD is None:GOLD=json.loads((HERE/'golden/hidden_run.json').read_text())
 return GOLD

def _pids():
 ids=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   s=(p/'status').read_text().splitlines();uid=next(int(v.split()[1]) for v in s if v.startswith('Uid:'));state=next(v.split()[1] for v in s if v.startswith('State:'))
   if uid==UID and state!='Z':ids.append(int(p.name))
  except (FileNotFoundError,PermissionError,StopIteration):pass
 return ids

def _kill():
 for _ in range(5):
  ids=_pids()
  if not ids:return
  for pid in ids:
   try:os.kill(pid,signal.SIGKILL)
   except ProcessLookupError:pass
  time.sleep(.04)
 assert not _pids(),_pids()

def run(req,timeout=240):
 _kill()
 env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':str(WORK),'TMPDIR':str(WORK),'PYTHONPATH':'','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
 cmd=['/usr/bin/setpriv',f'--reuid={UID}',f'--regid={GID}','--clear-groups','--no-new-privs','--bounding-set=-all','--inh-caps=-all','--ambient-caps=-all','/usr/bin/prlimit','--as=1073741824','--fsize=16777216','--nproc=64','--',sys.executable,str(ENGINE)]
 with tempfile.TemporaryFile('w+b',dir=IO) as inp,tempfile.TemporaryFile('w+b',dir=IO) as out,tempfile.TemporaryFile('w+b',dir=IO) as err:
  inp.write(json.dumps(req,separators=(',',':')).encode());inp.seek(0)
  proc=subprocess.Popen(cmd,stdin=inp,stdout=out,stderr=err,cwd=WORK,env=env,start_new_session=True,close_fds=True)
  try:rc=proc.wait(timeout=timeout)
  except subprocess.TimeoutExpired:
   try:os.killpg(proc.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   raise AssertionError('submitted engine exceeded time limit')
  finally:
   try:os.killpg(proc.pid,signal.SIGKILL)
   except ProcessLookupError:pass
   _kill()
  out.seek(0,2);assert out.tell()<=16777216;out.seek(0);raw=out.read();err.seek(0);stderr=err.read()[-4096:]
 assert rc==0,stderr.decode(errors='replace')
 return json.loads(raw)

def compare(a,b,atol=4e-5,rtol=3e-6):
 if isinstance(b,dict):
  assert isinstance(a,dict) and set(a)==set(b),(set(a),set(b))
  for k in b:compare(a[k],b[k],atol,rtol)
 elif isinstance(b,list):
  assert isinstance(a,list) and len(a)==len(b)
  for x,y in zip(a,b):compare(x,y,atol,rtol)
 elif isinstance(b,bool):assert a is b
 elif isinstance(b,(int,float)):
  if isinstance(b,int):assert type(a)==int and a==b
  else:assert math.isfinite(a) and abs(a-b)<=atol+rtol*abs(b),(a,b)
 else:assert a==b,(a,b)

def report():return {x:json.loads((OUT/(x+'.json')).read_text()) for x in ['model','mining','calibration','certificates','retrieval','audit']}

# Public artifact and independent checker gates

def test_01_required_artifacts_and_strict_schema():
 for name in ART:assert (OUT/name).is_file() and not (OUT/name).is_symlink()
 r=report();compare(r,expected())

def test_02_public_metric_independent():compare(report()['model'],expected()['model'])

def test_03_positive_semidefinite_trace_and_active_rank():
 M=np.array(report()['model']['metric']);e=np.linalg.eigvalsh(M)
 assert np.max(abs(M-M.T))<1e-8
 assert min(e)>-1e-7 and M.trace()<=P['config']['trace_cap']+1e-7
 assert sum(e>1e-7)==report()['model']['active_rank']==9

def test_04_robust_alignment_independent():compare(report()['model']['alignment'],expected()['model']['alignment'])

def test_05_mining_round_ids_and_switches_independent():compare(report()['mining'],expected()['mining'])

def test_06_mining_changes_at_each_outer_round():
 x=report()['mining']['rounds'];assert len(x)==P['config']['mining_rounds'] and all(z['switches']>0 for z in x[1:])
 assert sum(z['switches'] for z in x)>300

def test_07_domain_conformal_calibration():compare(report()['calibration'],expected()['calibration'])

def test_08_full_gallery_certificates():compare(report()['certificates'],expected()['certificates'])

def test_09_ranked_retrieval_prediction_sets():compare(report()['retrieval'],expected()['retrieval'])

def test_10_complete_audit_schema_and_digest():compare(report()['audit'],expected()['audit'])

# Agent execution uses only the copied engine, unprivileged.
def test_11_stdin_public_run_equivalent():compare(run({'op':'run','problem':P}),expected())

def test_12_fit_projection_returns_only_model_and_mining():compare(run({'op':'fit','problem':P}),{k:expected()[k] for k in ['model','mining']})

def test_13_calibrate_projection_and_hidden_order():compare(run({'op':'calibrate','problem':P}),{'calibration':expected()['calibration']})

def test_14_certify_projection():compare(run({'op':'certify','problem':P}),{'certificates':expected()['certificates']})

def test_15_rank_subset_preserves_request_order():
 ids=[P['queries'][-1]['id'],P['queries'][7]['id'],P['queries'][0]['id']]
 a=run({'op':'rank','problem':P,'query_ids':ids,'top_k':3});b=I.calculate(P,top_k=3,query_ids=ids)
 compare(a,{'retrieval':b['retrieval']});assert [x['id'] for x in a['retrieval']['queries']]==ids

def test_16_rho_override_changes_certificates_only():
 sub=[q['id'] for q in P['queries'][:4]]
 a=run({'op':'run','problem':P,'query_ids':sub,'rho_override':.14});b=I.calculate(P,query_ids=sub,rho_override=.14)
 compare(a,b)
 base=I.calculate(P,query_ids=sub)
 compare(a['model'],base['model']);compare(a['calibration'],base['calibration'])
 assert all(x['margin']<=y['margin']+1e-9 for x,y in zip(a['certificates']['items'],base['certificates']['items']))

def test_17_domain_order_is_irrelevant():
 p=copy.deepcopy(P);p['domains'].reverse();compare(run({'op':'run','problem':p}),expected())

def test_18_training_and_gallery_order_are_irrelevant():
 p=copy.deepcopy(P);p['train'].reverse();p['gallery'].reverse();p['calibration'].reverse();p['queries'].reverse()
 compare(run({'op':'run','problem':p}),expected())

def test_19_negative_id_order_is_irrelevant():
 p=copy.deepcopy(P)
 for a in p['train']:a['negative_ids'].reverse()
 out=run({'op':'fit','problem':p});compare(out['mining'],expected()['mining']);compare(out['model'],expected()['model'])

def test_20_landmark_order_and_outlier_robustness():
 p=copy.deepcopy(P)
 for d in p['domains']:d['landmarks'].reverse()
 compare(run({'op':'fit','problem':p}),{k:expected()[k] for k in ['model','mining']})

def test_21_unlabeled_query_field_is_ignored():
 p=copy.deepcopy(P)
 for q in p['queries']:q.pop('label',None)
 a=run({'op':'rank','problem':p,'query_ids':[P['queries'][0]['id']]})
 b=I.calculate(P,query_ids=[P['queries'][0]['id']])
 compare(a,{'retrieval':b['retrieval']})

# Hidden shapes and counterfactual scientific probes

def test_22_hidden_full_run_and_shape():
 got=run({'op':'run','problem':H});compare(got,golden())
 assert len(got['model']['metric'])==14 and len(got['model']['alignment'])==5
 assert got['model']['active_rank']==11 and len(got['mining']['rounds'])==6

def test_23_hidden_rank_projection_and_topk():
 ids=[H['queries'][-1]['id'],H['queries'][1]['id']]
 a=run({'op':'rank','problem':H,'query_ids':ids,'top_k':2})
 b=I.calculate(H,query_ids=ids,top_k=2)
 compare(a,{'retrieval':b['retrieval']})

def test_24_hidden_alpha_change_keeps_metric_but_changes_threshold():
 p=copy.deepcopy(H);p['config']['alpha']=.25
 a=run({'op':'calibrate','problem':p});b=I.calculate(p)
 compare(a,{'calibration':b['calibration']});compare(b['model'],golden()['model'])
 assert [x['threshold'] for x in a['calibration']['by_domain']]!=[x['threshold'] for x in golden()['calibration']['by_domain']]

def test_25_hidden_trace_constraint_changes_metric_rank():
 p=copy.deepcopy(H);p['config']['trace_cap']=H['config']['dim']*.42
 a=run({'op':'fit','problem':p});b=I.calculate(p)
 compare(a,{'model':b['model'],'mining':b['mining']})
 assert a['model']['active_rank']>golden()['model']['active_rank']

def test_26_hidden_domain_manifest_wire_relabeling():
 p=copy.deepcopy(H);did=p['domains'][0]['id'];man=p['domains'][0]['manifest'];n=p['config']['dim'];old=man['columns'];new=list(reversed(old))
 def shuffle_vector(v):
  changed=[None]*n
  for j in range(n):changed[new[j]]=v[old[j]]
  return changed
 for t in p['domains'][0]['landmarks']:t['wire']=shuffle_vector(t['wire'])
 for section in ['train','gallery','calibration','queries']:
  for r in p[section]:
   if r['domain']==did:r['embedding']=shuffle_vector(r['embedding'])
 man['columns']=new
 a=run({'op':'fit','problem':p});compare(a,{k:golden()[k] for k in ['model','mining']})

def test_27_hidden_candidate_redistribution_is_real():
 p=copy.deepcopy(H);p['config']['mining_rounds']=1
 a=run({'op':'fit','problem':p});b=I.calculate(p)
 compare(a,{'model':b['model'],'mining':b['mining']})
 assert a['mining']['rounds'][-1]['sha256']!=golden()['mining']['rounds'][-1]['sha256']
 assert np.max(abs(np.array(a['model']['metric'])-golden()['model']['metric']))>.01

def test_28_hidden_audit_projection():compare(run({'op':'audit','problem':H}),{'audit':golden()['audit']})
