"""Resident decode study. Run separately with stories-8M and stories-28M."""
import pathgpu as dev
from source import *
import random
rng=random.Random(2026122671)
base=HERE/('resident-'+model+'.jsonl')
if base.exists():raise FileExistsError(base)
name=dev.setup()
exe={m:dev.record(m) for m in dev.modes}
def logp(x):
    y=x.astype(float)-x.max(1,keepdims=True)
    return y-np.log(np.exp(y).sum(1,keepdims=True))
def store_row(data):
    with base.open('a',encoding='utf8')as f:f.write(json.dumps(data,allow_nan=False)+'\n')
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
print(name,model,B,flush=True)
for row,(book,offset,start,tok) in enumerate(passages()):
    ptime=time.perf_counter()
    kv,p=prefill(tok[:N]);p=int(p.argmax())
    rec={'device':name,'model':model,'book':book,'eighths':offset,'start':start,
         'prefill_ms':1000*(time.perf_counter()-ptime),'runs':{m:{'t':[],'g':[]} for m in dev.modes}}
    dev.put(tok)
    order=list(dev.modes)
    logs={};freecodes={}
    if row==0:
        for m in order:
            dev.set_prefix(kv,m)
            for j in range(3):dev.decode(exe[m],p,j%2)
    for trial in range(3):
        rng.shuffle(order)
        for m in order:
            tic=time.perf_counter()
            bound=dev.set_prefix(kv,m)
            pack_ms=(time.perf_counter()-tic)*1e3
            r=rec['runs'][m]
            r.setdefault('prep_ms',[]).append(pack_ms)
            r['bound']=bound
            for flag in (0,1):
                key='g' if flag else 't'
                duration=dev.decode(exe[m],p,flag)
                r[key].append(duration)
                if trial in (0,2):
                    z,accepted=dev.results()
                    h=digest(z)
                    if trial==2:
                        assert h==r[key+'_digest'] and accepted==r[key+'_pass']
                    else:
                        r[key+'_digest']=h;r[key+'_pass']=accepted
                        if flag:freecodes[m]=z.argmax(1)
                        else:logs[m]=z
    if offset==1:
        _,ref=prefill(tok[:N+STEPS])
        err=float(abs(logs['orig'][-1]-ref).max())
        assert err<.002
        rec['max_abs_vs_cpu']=err
    q0=logp(logs['orig'])
    for m in order:
        q=logp(logs[m])
        r=rec['runs'][m]
        r['top_agree']=int((q.argmax(1)==q0.argmax(1)).sum())
        r['kl']=float((np.exp(q0)*(q0-q)).sum(1).mean())
        r['mean_nll']=float(-q[np.arange(STEPS),tok[N+1:N+STEPS+1]].mean())
        r['greedy_agree']=int(np.cumprod(freecodes[m]==freecodes['orig']).sum())
    store_row(rec)
    print(row,book,offset,rec['runs']['packed']['t_pass'],rec['runs']['packed']['greedy_agree'],round(float(np.median(rec['runs']['packed']['g'])),2),flush=True)
dev.stop()
