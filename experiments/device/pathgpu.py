from source import *
import ctypes as c
ptr=c.c_void_p
P=c.byref
keep=os.add_dll_directory(str(lib))
builtins=c.WinDLL(str(lib/'nvrtc-builtins64_126.dll'))
rt=c.WinDLL(str(lib/'nvrtc64_120_0.dll'))
dr=c.WinDLL('nvcuda.dll')
def call(fn,*a):
    e=fn(*a)
    if e:
        msg=c.c_char_p()
        dr.cuGetErrorString(e,P(msg))
        raise RuntimeError(fn.__name__,e,msg.value)
def init():
    global ctx
    ctx=ptr()
    call(dr.cuInit,0)
    name=c.create_string_buffer(256)
    call(dr.cuDeviceGetName,name,256,0)
    call(dr.cuCtxCreate_v2,P(ctx),0,0)
    return name.value.decode()
def compile_gpu():
    p=ptr()
    src=(HERE/'steps.cu').read_bytes()
    if rt.nvrtcCreateProgram(P(p),src,b'read.cu',0,None,None):raise ValueError()
    opt=[b'--gpu-architecture=compute_61',b'--std=c++14',b'-DB='+str(B).encode()]
    e=rt.nvrtcCompileProgram(p,len(opt),(c.c_char_p*len(opt))(*opt))
    size=c.c_size_t()
    if e:
        rt.nvrtcGetProgramLogSize(p,P(size));log=c.create_string_buffer(size.value)
        rt.nvrtcGetProgramLog(p,log);raise RuntimeError(e,log.value)
    assert not rt.nvrtcGetPTXSize(p,P(size))
    txt=c.create_string_buffer(size.value)
    assert not rt.nvrtcGetPTX(p,txt)
    assert not rt.nvrtcDestroyProgram(P(p))
    mod=ptr();fun=ptr()
    call(dr.cuModuleLoadData,P(mod),txt)
    for f in 'begin ln qkv proj fwd back vocab pick orig halfraw byteraw halfcheck bytecheck packed'.split():
        fun=ptr()
        call(dr.cuModuleGetFunction,P(fun),mod,f.encode())
        kernels[f]=fun
def malloc(n):
    x=ptr()
    call(dr.cuMemAlloc_v2,P(x),c.c_size_t(n))
    return x
def write(x,a):
    a=np.ascontiguousarray(a)
    call(dr.cuMemcpyHtoD_v2,x,ptr(a.ctypes.data),c.c_size_t(a.nbytes))
def upload(a):
    x=malloc(a.nbytes);write(x,a)
    return x

kernels={}
modes='orig halfraw byteraw halfcheck bytecheck packed'.split()
def readbuf(d,shape,dtype='f'):
    a=np.empty(shape,dtype)
    call(dr.cuMemcpyDtoH_v2,ptr(a.ctypes.data),d,c.c_size_t(a.nbytes))
    return a
def launch(f,blocks,nt,*a):
    args=(ptr*len(a))(*[c.cast(P(x),ptr)for x in a])
    call(dr.cuLaunchKernel,kernels[f],blocks,1,1,nt,1,1,0,stream,args,None)
def floats(n):return malloc(n*4)
def setup():
    global w,st,z,u,x,f,att,scores,live,dec,bins,qkv,ids,stream
    name=init()
    compile_gpu()
    stream=ptr()
    call(dr.cuStreamCreate,P(stream),1)
    w={n:upload(a) for n,a in weights.items() if not n.endswith(('masked_bias','q_proj.weight','k_proj.weight','v_proj.weight'))}
    for i in range(8):
        a=f'h.{i}.attn.attention.'
        w[a+'qkv']=upload(np.concatenate([W(a+k+'_proj.weight')for k in 'qkv']))
    st=floats(4);ids=floats(STEPS);scores=floats(50257*STEPS);dec=floats(STEPS*128)
    x,z,att,f,qkv=[floats(m*B)for m in [1,1,1,4,3]]
    live=[floats(64*B) for _ in range(8)]
    bins=[[malloc(n)for n in (4*B*N,4*B*N,2*B*N,2*B*N,4*H*N,4*4*B,4*H)]for _ in range(8)]
    return name
def record(mode):
    call(dr.cuStreamBeginCapture_v2,stream,0)
    launch('begin',1,B,ids,st,w['wte.weight'],w['wpe.weight'],x)
    for i in range(8):
        a=f'h.{i}.'
        layer=a+'attn.attention.'
        launch('ln',1,B,x,w[a+'ln_1.weight'],w[a+'ln_1.bias'],z)
        launch('qkv',3*B//8,256,w[layer+'qkv'],z,qkv)
        launch(mode,16,160,c.c_int(i),st,qkv,*bins[i],live[i],att,dec)
        launch('proj',B//8,256,w[layer+'out_proj.weight'],att,w[layer+'out_proj.bias'],x)
        launch('ln',1,B,x,w[a+'ln_2.weight'],w[a+'ln_2.bias'],z)
        launch('fwd',4*B//8,256,w[a+'mlp.c_fc.weight'],z,w[a+'mlp.c_fc.bias'],f)
        launch('back',B//8,256,w[a+'mlp.c_proj.weight'],f,w[a+'mlp.c_proj.bias'],x)
    launch('ln',1,B,x,w['ln_f.weight'],w['ln_f.bias'],z)
    launch('vocab',(50257+7)//8,256,w['wte.weight'],z,scores,st)
    launch('pick',1,256,scores,st)
    graph=ptr();exe=ptr()
    call(dr.cuStreamEndCapture,stream,P(graph))
    call(dr.cuGraphInstantiateWithFlags,P(exe),graph,c.c_uint64(0))
    call(dr.cuGraphDestroy,graph)
    return exe
def set_prefix(kv,mode):
    worst=0.
    for b,(k,v) in zip(bins,kv):
        if mode=='orig' or mode.endswith('check') or mode=='packed':
            write(b[0],k.transpose(0,2,1));write(b[1],v.transpose(0,2,1))
        if mode=='orig':continue
        if mode.startswith('half'):
            kc=k.astype('e');vc=v.astype('e')
            u,w=kc.astype('f'),vc.astype('f')
        else:
            bits=16 if mode=='packed' else 8
            u,km,kc=quant(k,bits);w,vm,vc=quant(v,9 if bits==16 else 8)
            write(b[5],np.concatenate([km,vm],axis=1))
            if bits==16:write(b[4],np.packbits((vc>>8).astype('B'),axis=-1,bitorder='little'))
            else:kc=kc.astype('B')
            vc=vc.astype('B')
        write(b[2],kc.transpose(0,2,1));write(b[3],vc.transpose(0,2,1))
        if mode.endswith('raw'):continue
        e=np.linalg.norm(k.astype(float)-u,axis=2).max(1)
        rv=np.ptp(v.astype(float),axis=1)
        dv=np.max(abs(v.astype(float)-w),axis=1)
        mv=np.max(dv/np.where(rv==0,1,rv),axis=1)
        mv[((rv==0)&(dv>0)).any(1)]=np.inf
        r2=np.where(mv>.00198,-1,((2*(.00198-mv)/np.maximum(e,1e-30))*.999)**2).astype('f')
        write(b[6],r2)
        bound=np.where(r2>=0,mv+.5*e*np.sqrt(np.maximum(0,r2.astype(float))/(1-2**-24)**16+1.e-40),0)
        worst=max(worst,float(bound.max()))
    assert worst<=.00198
    return worst
def decode(exe,first,free):
    write(st,np.array([0,free,first,first],dtype='i'))
    a,b=ptr(),ptr()
    for v in (a,b):call(dr.cuEventCreate,P(v),0)
    call(dr.cuEventRecord,a,stream)
    for j in range(STEPS):
        call(dr.cuGraphLaunch,exe,stream)
    call(dr.cuEventRecord,b,stream)
    call(dr.cuEventSynchronize,b)
    ms=c.c_float()
    call(dr.cuEventElapsedTime,P(ms),a,b)
    for v in (a,b):call(dr.cuEventDestroy_v2,v)
    return ms.value
def results():
    logits=readbuf(scores,(STEPS,50257))
    h=readbuf(dec,(STEPS,8,H),'i')
    assert np.all((h==0)|(h==1)) and np.isfinite(logits).all()
    return logits,int(h.sum())
def put(ids0):write(ids,ids0[N:N+STEPS])
def stop():
    call(dr.cuCtxDestroy_v2,ctx)
if __name__=='__main__':
    print(setup(),B,flush=True)
    ex=[record(m)for m in modes]
    _,_,_,toks=next(passages())
    kv,p=prefill(toks[:N]);p=int(p.argmax())
    _,end=prefill(toks[:N+STEPS])
    put(toks)
    for m,graph in zip(modes,ex):
        set_prefix(kv,m)
        for _ in range(2):t=decode(graph,p,0)
        l,d=results()
        print(m,d,t,float(np.max(abs(end-l[-1]))),l[-1].argmax(),int(end.argmax()),flush=True)
        if m=='orig':assert np.max(abs(end-l[-1]))<.002
    stop()
