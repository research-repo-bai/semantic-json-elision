"""Actual Metal inference and thread-confined MaskForge sessions."""
import ctypes as C
import importlib.util
import json
import os
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor

BASE=Path(__file__).resolve().parent;ROOT=BASE.parent
LIB_DIR=Path(os.environ.get('LLAMA_CPP_LIB_PATH',str(Path(next(iter(importlib.util.find_spec('llama_cpp').submodule_search_locations)))/'lib')))
os.environ['LLAMA_CPP_LIB_PATH']=str(LIB_DIR)
os.environ['OMP_NUM_THREADS']='4';os.environ['VECLIB_MAXIMUM_THREADS']='4'
os.environ.pop('GGML_METAL',None)
import numpy as np
from llama_cpp import llama_cpp as low
from llama_cpp import _internals as internals
spec=importlib.util.spec_from_file_location('cpu_generation',ROOT/'code/cpu.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
INPUTS=json.loads((ROOT/'.build/inputs/metal_requests.json').read_text());core.INPUTS=INPUTS
RUNTIME=json.loads((ROOT/'data/environment.json').read_text())['metal']
RUNTIME['model_path']=os.environ.get('ELISION_MODEL',RUNTIME['model_path'])
WIDTH=151936;EOS=151645;CLOCK=time.perf_counter_ns
PIECES={i:bytes(b) for i,b in json.loads((ROOT/'.build/inputs/vocab_qwen.json').read_text())['tokens']}

class Metal:
    def __init__(self):
        self.ggml=low._lib
        self.library=C.CDLL(str(LIB_DIR/'libggml-metal.dylib'))
        self.library.ggml_backend_metal_reg.argtypes=[];self.library.ggml_backend_metal_reg.restype=C.c_void_p
        signatures={'ggml_backend_register':([C.c_void_p],None),'ggml_backend_dev_count':([],C.c_size_t),'ggml_backend_dev_get':([C.c_size_t],C.c_void_p),'ggml_backend_dev_type':([C.c_void_p],C.c_int),'ggml_backend_dev_name':([C.c_void_p],C.c_char_p),'ggml_backend_dev_memory':([C.c_void_p,C.POINTER(C.c_size_t),C.POINTER(C.c_size_t)],None)}
        for name,(args,res) in signatures.items():getattr(self.ggml,name).argtypes=args;getattr(self.ggml,name).restype=res
        self.ggml.ggml_backend_register(self.library.ggml_backend_metal_reg())
        assert low.llama_supports_gpu_offload(),'Metal registry must be visible to the exact model binding'
        devices=[self.ggml.ggml_backend_dev_get(i) for i in range(self.ggml.ggml_backend_dev_count())]
        self.device=next(d for d in devices if self.ggml.ggml_backend_dev_type(d)==1)
        self.name=self.ggml.ggml_backend_dev_name(self.device).decode();assert self.name=='MTL0'
        self.peak=0;self.stop=threading.Event();self.error=None
        self.thread=threading.Thread(target=self.monitor,name='own-metal-memory',daemon=True);self.thread.start()
    def allocated(self):
        free=C.c_size_t();total=C.c_size_t();self.ggml.ggml_backend_dev_memory(self.device,C.byref(free),C.byref(total))
        return total.value-free.value,total.value
    def monitor(self):
        path=os.environ.get('GPU_TELEMETRY_FILE')
        while not self.stop.is_set():
            try:
                allocated,recommended=self.allocated();self.peak=max(self.peak,allocated)
                if path:
                    p=Path(path);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps({'allocated_bytes':allocated,'peak_allocated_bytes':self.peak,'recommended_bytes':recommended,'monotonic_ns':CLOCK()}));tmp.replace(p)
                if allocated>=8*1024**3:self.error='8GiB own Metal allocation limit';return
            except Exception as e:self.error=repr(e);return
            self.stop.wait(.25)
    def check(self):
        assert self.error is None,self.error
        allocated,_=self.allocated();self.peak=max(self.peak,allocated);assert allocated<8*1024**3
    def close(self):self.stop.set();self.thread.join()

class Model:
    def __init__(self,metal,batch_size):
        self.metal=metal;self.batch_size=batch_size
        low.llama_backend_init()
        mp=low.llama_model_default_params();mp.n_gpu_layers=0x7fffffff;mp.load_mode=low.LLAMA_LOAD_MODE_MMAP
        start=CLOCK();self.model=internals.LlamaModel(path_model=RUNTIME['model_path'],params=mp,verbose=True)
        assert self.model.n_vocab()==WIDTH and self.model.token_eos()==EOS
        cp=low.llama_context_default_params();cp.n_ctx=2048*batch_size;cp.n_seq_max=batch_size
        cp.n_batch=512 if batch_size==4 else 128;cp.n_ubatch=128;cp.n_threads=4;cp.n_threads_batch=4
        cp.offload_kqv=True;cp.op_offload=True;cp.flash_attn_type=low.LLAMA_FLASH_ATTN_TYPE_DISABLED
        self.ctx=internals.LlamaContext(model=self.model,params=cp,verbose=True)
        self.batch=internals.LlamaBatch(n_tokens=cp.n_batch,embd=0,n_seq_max=batch_size,verbose=True)
        assert low.llama_n_ctx_seq(self.ctx.ctx)==2048 and low.llama_n_seq_max(self.ctx.ctx)==batch_size
        metal.check();allocated,_=metal.allocated();assert allocated>1024**3,'model must actually allocate Metal buffers'
        self.setup={'model_load_and_context_ns':CLOCK()-start,'metal_allocated_after_load':allocated,'n_seq_max':batch_size,'n_ctx':cp.n_ctx,'n_ctx_seq':2048,'n_batch':cp.n_batch,'n_ubatch':128,'offload_kqv':True,'op_offload':True,'n_gpu_layers':-1,'gpu_device':metal.name,'sampling_location':'host','flash_attention':False}
        self.forward([(t,i,0,i==len(x)-1) for x in [self.tokenize('JSON value:')] for i,t in enumerate(x)])
        self.reset()
    def tokenize(self,text):return self.model.tokenize(text.encode(),add_bos=False,special=True)
    def reset(self):low.llama_memory_clear(self.ctx.memory,True)
    def forward(self,rows):
        start=CLOCK();forward=0;readback=0;logits={};chunks=[]
        for offset in range(0,len(rows),128):
            chunk=rows[offset:offset+128];b=self.batch.batch;b.n_tokens=len(chunk)
            for i,(token,pos,seq,output) in enumerate(chunk):
                b.token[i]=token;b.pos[i]=pos;b.seq_id[i][0]=seq;b.n_seq_id[i]=1;b.logits[i]=output
            began=CLOCK();self.ctx.decode(self.batch);low.llama_synchronize(self.ctx.ctx);ended=CLOCK();forward+=ended-began
            read_start=CLOCK()
            for i,(_,_,seq,output) in enumerate(chunk):
                if output:logits[seq]=np.ctypeslib.as_array(self.ctx.get_logits_ith(i),shape=(WIDTH,)).copy()
            readback+=CLOCK()-read_start;chunks.append({'tokens':len(chunk),'active_sequences':len({x[2] for x in chunk}),'begin_ns':began,'end_ns':ended})
        self.metal.check()
        return logits,{'begin_ns':start,'end_ns':CLOCK(),'forward_host_sync_ns':forward,'logits_readback_ns':readback,'chunks':chunks}
    def close(self):self.batch.close();self.ctx.close();self.model.close()

class Sessions:
    """Every Native call, including creation/free/advance, stays in one thread."""
    def __init__(self,cases):
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='native-mask')
        self.pool.submit(self.initialize,cases).result()
    def initialize(self,cases):
        self.owner=threading.get_ident();self.native=core.Native();self.bounds=[self.native.bind(c['schema']) for c in cases];self.sessions=[];self.peers=[]
    def affinity(self):assert threading.get_ident()==self.owner
    def begin(self,mode,check):
        self.affinity();assert not self.sessions
        self.sessions=[self.native.session(b,mode) for b in self.bounds]
        self.peers=[self.native.session(b,3 if mode==0 else 0) for b in self.bounds] if check else []
    def masks(self,active):
        self.affinity();out={};traces=[]
        for i in active:
            begin=CLOCK();packed=(C.c_uint8*core.MASK_BYTES)();self.native.mask(self.sessions[i],packed);end=CLOCK()
            info=self.native.info(self.sessions[i])
            if self.peers:
                other=(C.c_uint8*core.MASK_BYTES)();self.native.mask(self.peers[i],other)
                assert bytes(packed)==bytes(other),f'full mask parity seq={i}'
                assert info[1:3]+info[4:]==self.native.info(self.peers[i])[1:3]+self.native.info(self.peers[i])[4:]
            out[i]=(packed,info);traces.append({'seq':i,'begin_ns':begin,'end_ns':end,'worker_thread':self.owner})
        return out,traces
    def advance(self,tokens):
        self.affinity();start=CLOCK();infos={}
        for i,t in tokens.items():
            self.native.advance(self.sessions[i],t)
            if self.peers:self.native.advance(self.peers[i],t)
            infos[i]=self.native.info(self.sessions[i])
            if self.peers:assert infos[i][1:3]+infos[i][4:]==self.native.info(self.peers[i])[1:3]+self.native.info(self.peers[i])[4:]
        return infos,CLOCK()-start
    def finish(self):
        self.affinity();out=[self.native.info(s) for s in self.sessions]
        for s in self.sessions+self.peers:self.native.lib.mf_session_free(s)
        self.sessions=[];self.peers=[];return out
    def destroy(self):
        if self.sessions:self.finish()
        for b in self.bounds:self.native.lib.mf_bound_free(b)
        self.native.lib.mf_engine_free(self.native.engine)
    def close(self):self.pool.submit(self.destroy).result();self.pool.shutdown()

def generate(model,sessions,cases,seed,mode,overlap,check=False):
    rngs=[np.random.default_rng(seed) for _ in cases];tokens=[[] for _ in cases];parts=[[] for _ in cases]
    finished={};assembled={};first={};last_non_eos={};mask_work=[0]*len(cases);checks=[0]*len(cases);traces=[];step_times=[]
    began=CLOCK();sessions.pool.submit(sessions.begin,mode,check).result();model.reset()
    prompts=[model.tokenize(c['prompt']) for c in cases]
    assert all(len(p)+512<=2048 for p in prompts)
    active=list(range(len(cases)));rows=[(t,pos,i,pos==len(p)-1) for i,p in enumerate(prompts) for pos,t in enumerate(p)]
    for step in range(512):
        start=CLOCK()
        future=sessions.pool.submit(sessions.masks,active) if overlap else None
        logits,forward=model.forward(rows)
        if not overlap:future=sessions.pool.submit(sessions.masks,active)
        masks,mask_traces=future.result();ready=CLOCK()
        picked={};sampling_start=CLOCK()
        for i in active:
            packed,_=masks[i];t=core.sample(logits[i],packed,rngs[i]);picked[i]=t;tokens[i].append(t)
            if t!=EOS:
                parts[i].append(PIECES[t])
            if check:checks[i]+=1
        sampling=CLOCK()-sampling_start
        infos,advance=sessions.pool.submit(sessions.advance,picked).result();accepted=CLOCK()
        for i,t in picked.items():
            if t!=EOS:first.setdefault(i,accepted-began);last_non_eos[i]=accepted-began
        for mt in mask_traces:
            mask_work[mt['seq']]+=mt['end_ns']-mt['begin_ns'];mt.update(step=step,forward_begin_ns=forward['begin_ns'],forward_end_ns=forward['end_ns'])
            mt['host_decode_interval_overlap_ns']=max(0,min(mt['end_ns'],forward['end_ns'])-max(mt['begin_ns'],forward['begin_ns']))
        traces.extend(mask_traces)
        step_times.append({'step':step,'active_sequences':len(active),'prefill':step==0,'wall_ns':accepted-start,
            **forward,'mask_ready_ns':ready,'uncovered_mask_wait_ns':max(0,max(t['end_ns'] for t in mask_traces)-forward['end_ns']),
            'sampling_ns':sampling,'advance_ns':advance})
        remaining=[];rows=[]
        for i in active:
            t=picked[i]
            assert bool(infos[i][4])==(t==EOS)
            if t==EOS or step==511:
                assembled[i]=b''.join(parts[i]).decode('utf-8',errors='replace');finished[i]=CLOCK()-began
            else:remaining.append(i);rows.append((t,len(prompts[i])+step,i,True))
        active=remaining
        if not active:break
    ended=CLOCK();info=sessions.pool.submit(sessions.finish).result();output=[]
    for i,c in enumerate(cases):
        text=assembled[i]
        try:
            value=json.loads(text);valid=True;unique=isinstance(value,list) and len({json.dumps(v,sort_keys=True,separators=(',',':')) for v in value})==len(value);expected=value==c['expected_value_posthoc_only']
        except (ValueError,TypeError):valid=unique=expected=False
        non_eos=len(tokens[i])-(tokens[i][-1]==EOS);ttft=first.get(i)
        output.append({'case':c['name'],'repo':c['repo'],'seed':seed,'arm':'upstream_off' if mode==0 else 'compatible_on',
            'total_ns':finished[i],'ttft_ns':ttft,'tpot_ns':None if non_eos<2 else (last_non_eos[i]-ttft)/(non_eos-1),
            'token_ids':tokens[i],'output':text,'prompt_tokens':len(prompts[i]),'new_tokens':len(tokens[i]),'non_eos_tokens':non_eos,
            'stopped_at_eos':tokens[i][-1]==EOS,'json_parse_ok':valid,'unique_items':unique,'expected_match':expected,
            'mask_work_ns':mask_work[i],'selected_masks':info[i][0],'retained_bytes':info[i][1],'peak_retained_bytes':info[i][2],
            'shared_score_mask_checks':checks[i]})
    return {'kind':'generation_cohort','arm':'upstream_off' if mode==0 else 'compatible_on','seed':seed,'overlap':overlap,
        'cohort_total_ns':ended-began,'requests':output,'steps':step_times,'mask_traces':traces,
        'metal_peak_allocated_bytes':model.metal.peak,'correctness_only':check,
        'timing_scope':'host decode/synchronize and CPU task intervals; no direct GPU kernel timestamps'}
