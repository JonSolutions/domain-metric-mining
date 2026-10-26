#!/usr/bin/env python3
"""Build sealed hidden reference using checker, not the submission oracle."""
import json,hashlib,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tests'))
import independent
prob=json.loads((root/'tests/hidden/problem.json').read_text())
ref=independent.calculate(prob)
p=root/'tests/golden/hidden_run.json';p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(json.dumps(ref,sort_keys=True,separators=(',',':'))+'\n')
digest=hashlib.sha256(p.read_bytes()).hexdigest()
(root/'authoring/provenance/reference-generation.json').write_text(json.dumps({'source':'tests/independent.py','hidden_reference_sha256':digest,'generator':'authoring/generate.py','hidden_seed':714299},sort_keys=True,indent=2)+'\n')
print('sealed reference hash',digest)
