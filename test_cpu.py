import tempfile
import numpy as np
import sys, subprocess, json
from pathlib import Path
with tempfile.TemporaryDirectory() as tmp:
    for steps in [2,12]:
        for name,cfg,u,mask,val in [('cfg',2,1,False,0),('base-on',1,2,False,10),('pr-off',1,2,False,10),('pr-on',1,2,True,5)]:
            d=Path(tmp)/str(steps)/name
            d.mkdir(parents=True)
            (d/'step.json').write_text(json.dumps(dict(initial_sha256='simulated',timestep=1,shape=[3],mask=mask,cfg=cfg,ulysses=u)))
            (d/'run.json').write_text(json.dumps(dict(settings={},prompts={},model='test',torch=None,vllm=None,gpus=[])))
            np.save(d/'noise.npy',np.ones(3)*float(100+val))
            if steps==12:
                np.save(d/'rgb0.npy',np.full((49,480,800,3),val/100,dtype=np.float32))
    args=[sys.executable,'compare.py',tmp]
    subprocess.run(args,check=True)
    metrics=json.loads((Path(tmp)/'12'/'metrics.json').read_text())
    assert np.isclose(metrics['base-on']['rel_l2'],.1) and np.isclose(metrics['pr-on']['rel_l2'],.05)
    assert np.isclose(metrics['pr-on']['psnr_db']-metrics['base-on']['psnr_db'],20*np.log10(2))
    assert metrics['base_on_equals_pr_off_rgb']
    f=Path(tmp)/'2'/'pr-on'/'step.json'
    f.write_text(f.read_text().replace('simulated','other'))
    assert subprocess.run(args,capture_output=True).returncode!=0
    print('Synthetic CPU metrics and mismatched initial state rejection passed')
