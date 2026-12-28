"""Re-create every frozen block, test FMA rounding and guard bounds with exact ratios."""
from source import *
from fractions import Fraction as F
def fi(x):
    a,b=float(x).as_integer_ratio()
    return a*((1<<149)//b)
def array(x):return np.frompyfunc(fi,1,1)(x)
def check_decode(decoded,code,params):
    low=array(np.nextafter(decoded,np.float32(-np.inf)))
    high=array(np.nextafter(decoded,np.float32(np.inf)))
    real=array(params[:,0:1,:])+array(params[:,1:2,:])*code.astype(object)
    rounded=array(decoded)
    equal=(decoded.view('uint32')&1)==0
    assert np.all((2*real>low+rounded)|((2*real==low+rounded)&equal))
    assert np.all((2*real<high+rounded)|((2*real==high+rounded)&equal))
    return rounded
def run():
    from pathgpu import set_prefix
    lines=[json.loads(t) for t in (HERE/('resident-'+model+'.jsonl')).read_text().splitlines()]
    import pathgpu as path
    path.bins=[list(range(7)) for _ in range(8)]
    grabs=[]
    def spy(i,a):
        if i==6:grabs.append(a)
    path.write=spy
    out={m:{'maximum':0.,'reject_all':0,'heads':0}for m in ['packed','halfcheck','bytecheck']}
    for row,(b,j,st,ids) in zip(lines,passages(),strict=True):
        assert row['book']==b and row['eighths']==j and row['start']==st
        kv,_=prefill(ids[:N])
        for mode,a in out.items():
            grabs.clear()
            top=set_prefix(kv,mode)
            assert top==row['runs'][mode]['bound']
            for (k,v),r in zip(kv,grabs,strict=True):
                a['heads']+=16
                a['reject_all']+=int((r<0).sum())
                if not (r>=0).any():continue
                if mode=='halfcheck':
                    uk=array(k.astype('e').astype('f'));uv=array(v.astype('e').astype('f'))
                else:
                    ak,km,kc=quant(k,16 if mode=='packed'else 8)
                    uk=check_decode(ak,kc,km)
                    av,meta,codes=quant(v,9 if mode=='packed'else 8)
                    if mode=='packed':
                        high=np.packbits((codes>>8).astype('B'),axis=-1,bitorder='little')
                        restore=codes.astype('B').astype('H')+np.unpackbits(high,axis=-1,bitorder='little').astype('H')*256
                        assert np.array_equal(restore,codes)
                    uv=check_decode(av,codes,meta)
                err_k=(array(k)-uk)**2
                err_v=abs(array(v)-uv).max(1)
                ranges=array(v.max(1))-array(v.min(1))
                for i in range(H):
                    if r[i]<0:continue
                    e2=F(int(err_k[i].sum(1).max()),1<<298)
                    assert all(z or x==0 for x,z in zip(err_v[i],ranges[i]))
                    ve=max(F(int(x),max(1,int(z)))for x,z in zip(err_v[i],ranges[i]))
                    limit=(F(float(r[i]))+F(D,1<<149))/(1-F(1,1<<24))**D
                    tol=F(99,50000)-ve
                    assert tol>=0 and e2*limit<=4*tol**2
                    a['maximum']=max(a['maximum'],float(ve)+.5*math.sqrt(float(limit*e2)))
        print(model,b,j,'pass',flush=True)
    print(out)
    (HERE/('audit-'+model+'.json')).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run()
