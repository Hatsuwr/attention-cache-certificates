from pathlib import Path
import json
import numpy as np
p=Path(__file__).resolve().parent
def read(f):return (p/f).read_text(encoding='utf8')
def report(model,d):
    r=[json.loads(s) for s in read('resident-'+model+'.jsonl').splitlines()]
    assert len(r)==24 and len(set((a['book'],a['eighths']) for a in r))==24
    checks=[a['max_abs_vs_cpu']for a in r if 'max_abs_vs_cpu'in a];assert len(checks)==6
    ans={'max_abs_vs_cpu':max(checks),'prefill_median_ms':float(np.median([a['prefill_ms'] for a in r]))}
    for m in r[0]['runs']:
        data=[a['runs'][m] for a in r]
        def agg(k):return np.array([a[k]for a in data])
        def ct(k):return int(agg(k).sum())
        def tmed(k):return np.array([np.median(a[k])for a in data])
        checked=m in ('bytecheck','halfcheck','packed')
        size={'orig':8*d*128,'halfraw':4*d*128,'halfcheck':4*d*128,'byteraw':2*d*128+16*d,
              'bytecheck':2*d*128+16*d,'packed':128*d*25//8+16*d}[m]
        C=len(r)*24*8*16
        c={'nheads':C,'frozen':size+4*checked,'backup':int(checked)*8*d*128,
           'agreed':ct('top_agree'),'prefix_tokens':ct('greedy_agree'),'same':int((agg('greedy_agree')==24).sum()),
           'nll':float(agg('mean_nll').mean()),'kl':float(agg('kl').mean()),
           'max_bound_fp':float(agg('bound').max()),'preparation_ms':float(np.median(tmed('prep_ms')))}
        for k in ['t','g']:
            a=tmed(k)
            assert all(len(d[k])==3 for d in data)
            ref=np.array([np.median(a['runs']['halfraw'][k])for a in r])
            med=ct(k+'_pass')
            assert 0<=med<=C
            c[k]={'count':med,'restores':C-med,'ms':np.quantile(a,[.25,.5,.75]).tolist(),
                  'vs_fp16_paired':np.quantile(a/ref,[.25,.5,.75]).tolist(),
                  'mean_prefix_bytes':(med*size+(C-med)*8*d*128)/C+4*checked}
        if m=='bytecheck' and c['t']['count']==0:
            assert all(a['runs'][m]['t_digest']==a['runs']['orig']['t_digest']for a in r)
        ans[m]=c
        print(model,m,c['frozen'],c['t']['count'],c['g']['count'],c['agreed'],c['same'],round(c['nll'],6),round(c['kl'],9),np.round(c['g']['ms'],3),np.round(c['g']['vs_fp16_paired'],4))
    print('max diff',max(checks))
    return ans
s={m:report(m,d)for m,d in [('stories-8M',16),('stories-28M',32)]}
(p/'summary.json').write_text(json.dumps(s,indent=2)+'\n',encoding='utf8')
