"""Frozen prefills for resident GPU replay, two TinyStories models."""
import os
for nm in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[nm]='1'
from pathlib import Path
import time,math,json,hashlib,regex,sys
import numpy as np
HERE=Path(__file__).resolve().parent
raw=Path(os.environ.get('ATTENTION_INPUTS', HERE/'inputs')).resolve()
model=sys.argv[1] if len(sys.argv)>1 else 'stories-8M'
assert model in ('stories-8M','stories-28M')
cache=raw/model
lib=Path(os.environ.get('ATTENTION_NVRTC', HERE/'nvrtc')).resolve()
idx=json.loads((HERE/'input-index.json').read_text())
for name in ['config.json','tokenizer.json','model.safetensors']:
    with (cache/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==idx[model+'/'+name]['sha256']
with (cache/'model.safetensors').open('rb') as f:
    n=int.from_bytes(f.read(8),'little')
    meta=json.loads(f.read(n))
weights={}
for name,x in meta.items():
    if name.startswith('transformer.') and x['dtype']=='F32':
        weights[name[12:]]=np.memmap(cache/'model.safetensors',mode='r',dtype='<f4',shape=tuple(x['shape']),offset=8+n+x['data_offsets'][0])
W=weights.__getitem__
N,H,D=128,16,W('wte.weight').shape[1]//16
B=H*D
STEPS=24
MODE=['float','half','byte','packed','guard']
def norm(x,ln):
    z=x-x.mean(1,keepdims=True)
    return z/np.sqrt((z*z).mean(1,keepdims=True)+1e-5)*W(ln+'.weight')+W(ln+'.bias')
def affine(x,n):return x@W(n+'.weight').T+W(n+'.bias')
def prep(x,i):
    h=f'h.{i}.'
    y=norm(x,h+'ln_1')
    return tuple(np.ascontiguousarray((y@W(h+'attn.attention.'+nm+'_proj.weight').T).reshape(-1,H,D).transpose(1,0,2)) for nm in 'qkv')
def finish(x,z,i):
    h=f'h.{i}.'
    x=x+affine(z.transpose(1,0,2).reshape(-1,H*D),h+'attn.attention.out_proj')
    y=affine(norm(x,h+'ln_2'),h+'mlp.c_fc')
    t=np.float32(math.sqrt(2/math.pi))
    return x+affine(.5*y*(1+np.tanh(t*(y+.044715*y*y*y))),h+'mlp.c_proj')
def attention(q,k,v,mask=False):
    s=q@k.transpose(0,2,1)
    if mask:
        m=np.arange(q.shape[1])
        s[:,m[:,None]<m[None,:]]=-np.inf
    u=np.exp(s-s.max(-1,keepdims=True))
    return (u/u.sum(-1,keepdims=True))@v
def outputs(x):
    return norm(x[-1:],'ln_f')@W('wte.weight').T
def prefill(ids):
    assert len(ids)<=256
    x=W('wte.weight')[ids]+W('wpe.weight')[:len(ids)]
    out=[]
    for i in range(8):
        q,k,v=prep(x,i)
        out.append((k,v))
        x=finish(x,attention(q,k,v,True),i)
    return out,outputs(x)[0]
def quant(x,b):
    lo=x.min(1,keepdims=True)
    delta=(x.max(1,keepdims=True)-lo)/((1<<b)-1)
    c=np.clip(np.rint((x.astype(float)-lo)/np.where(delta==0,1,delta)),0,(1<<b)-1).astype(np.uint16)
    y=(delta.astype(float)*c+lo).astype('f')
    return y,np.concatenate([lo,delta],1),c

def passages():
    tokenize=encoder(json.loads((cache/'tokenizer.json').read_bytes()))
    for i in [11,55,1661,35,1342,36]:
        f=f'public-texts/pg{i}.txt'
        data=(raw/f).read_bytes()
        assert hashlib.sha256(data).hexdigest()==idx[f]['sha256']
        text=data.decode('utf-8-sig').replace('\r\n','\n')
        toks=tokenize(text[text.index('\n',text.index('*** START OF'))+1:])
        for j in (1,3,5,7):
            a=len(toks)*j//8
            assert all(a+N+STEPS+1<=b or a>=b+1025 for b in (len(toks)//4,3*len(toks)//4))
            yield (i,j,a,np.array(toks[a:a+N+STEPS+1],dtype='i'))

def encoder(tok):
    vocab = tok["model"]["vocab"]
    rev = {n: k for k, n in vocab.items()}
    merges = {
        tuple(pair.split(" ")): ix for ix, pair in enumerate(tok["model"]["merges"])
    }
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    trans = {b: chr(b) for b in keep}
    trans.update(
        {b: chr(256 + j) for j, b in enumerate(i for i in range(256) if i not in trans)}
    )
    pat = regex.compile(
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
    )
    tokens = {}

    def encode(txt):
        ids = []
        for word in pat.findall(txt):
            if word not in tokens:
                seq = [trans[c] for c in word.encode("utf8")]
                while len(seq) > 1:
                    pair = min(zip(seq, seq[1:]), key=lambda x: merges.get(x, 1e9))
                    if pair not in merges:
                        break
                    nxt = []
                    i = 0
                    while i < len(seq):
                        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
                            nxt.append("".join(pair))
                            i += 2
                        else:
                            nxt.append(seq[i])
                            i += 1
                    seq = nxt
                tokens[word] = [vocab[z] for z in seq]
            ids.extend(tokens[word])
        assert "".join(rev[x] for x in ids) == "".join(
            trans[c] for c in txt.encode("utf8")
        )
        return ids

    return encode


