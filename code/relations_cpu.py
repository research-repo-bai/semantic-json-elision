"""Real CPU inference with production OC off/on and exact full-vocabulary checks."""
import argparse,ctypes as C,importlib.util,json,os,time
from pathlib import Path
os.environ['GGML_METAL']='0';os.environ['OMP_NUM_THREADS']='4';os.environ['VECLIB_MAXIMUM_THREADS']='4'
import numpy as np
from llama_cpp import Llama
B=Path(__file__).resolve().parent;R=B.parent
spec=importlib.util.spec_from_file_location('existing_cpu_sampler',R/'code/cpu.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
WIDTH=151936;EOS=151645;SIZE=(WIDTH+7)//8
class Native:
 def __init__(self,name):
  self.lib=C.CDLL(str(R/'.build/target/release/libelision_runtime.dylib'))
  for name_,(args,result) in {'oc_last_error':([],C.c_char_p),'oc_bound_new':([C.c_char_p,C.c_char_p],C.c_void_p),'oc_session_new':([C.c_void_p,C.c_uint8],C.c_void_p),'oc_mask':([C.c_void_p,C.c_void_p,C.c_size_t],C.c_int),'oc_advance':([C.c_void_p,C.c_uint32],C.c_int),'oc_info':([C.c_void_p,C.c_void_p],C.c_int),'oc_bound_free':([C.c_void_p],None),'oc_session_free':([C.c_void_p],None)}.items():
   f=getattr(self.lib,name_);f.argtypes=args;f.restype=result
  self.bound=self.lib.oc_bound_new(str(R/'.build/inputs/relations_qwen.json').encode(),name.encode());assert self.bound,self.lib.oc_last_error().decode()
 def session(self,mode):
  s=self.lib.oc_session_new(self.bound,mode);assert s,self.lib.oc_last_error().decode();return s
 def mask(self,s,out):assert self.lib.oc_mask(s,out,len(out))==0,self.lib.oc_last_error().decode()
 def advance(self,s,t):assert self.lib.oc_advance(s,t)==0,self.lib.oc_last_error().decode()
 def info(self,s):
  a=(C.c_uint64*4)();assert self.lib.oc_info(s,a)==0;return list(a)
 def close(self):self.lib.oc_bound_free(self.bound)
def quality(case,text):
 try:
  v=json.loads(text);valid=isinstance(v,dict) and set(v)==set(case['value'])
  if case['family']=='mcp_capture':valid=valid and isinstance(v['id'],str) and v['id']==v['toolUseId']
  else:valid=valid and all(isinstance(x,str) and x in case['imports']['bom_refs'] for x in v.values())
  return {'json_ok':True,'semantic_valid':bool(valid),'expected_match':v==case['value']}
 except (ValueError,TypeError,KeyError):return {'json_ok':False,'semantic_valid':False,'expected_match':False}
def run(llm,native,case,prompt,seed,mode,pieces,check=False):
 packed=(C.c_uint8*SIZE)();other=(C.c_uint8*SIZE)();rng=np.random.default_rng(seed);tokens=[];parts=[];counts=0;timing={k:0 for k in ['prefill_ns','forward_ns','mask_ns','sampling_ns','advance_ns']}
 start=time.perf_counter_ns();s=native.session(mode);peer=native.session(3 if mode==0 else 0) if check else None
 try:
  llm.reset();ids=llm.tokenize(prompt.encode(),add_bos=False,special=True);assert len(ids)+192<=2048
  t=time.perf_counter_ns();llm.eval(ids);timing['prefill_ns']=time.perf_counter_ns()-t
  for step in range(192):
   logits=np.ctypeslib.as_array(llm._ctx.get_logits(),shape=(WIDTH,))
   t=time.perf_counter_ns();native.mask(s,packed);timing['mask_ns']+=time.perf_counter_ns()-t
   if peer:
    native.mask(peer,other);assert bytes(packed)==bytes(other),(case['name'],step,'mask');assert native.info(s)==native.info(peer),(case['name'],step,'observations');counts+=1
   t=time.perf_counter_ns();token=core.sample(logits,packed,rng);timing['sampling_ns']+=time.perf_counter_ns()-t
   t=time.perf_counter_ns();native.advance(s,token);timing['advance_ns']+=time.perf_counter_ns()-t
   if peer:native.advance(peer,token);assert native.info(s)==native.info(peer)
   tokens.append(token)
   if token==EOS:break
   parts.append(pieces[token]);t=time.perf_counter_ns();llm.eval([token]);timing['forward_ns']+=time.perf_counter_ns()-t
  output=b''.join(parts).decode('utf-8',errors='replace');total=time.perf_counter_ns()-start;stopped=tokens[-1]==EOS;assert bool(native.info(s)[3])==stopped
  return {'kind':'model','case':case['name'],'family':case['family'],'seed':seed,'mode':mode,'total_ns':total,**timing,'residual_ns':total-sum(timing.values()),'tokens':tokens,'output':output,'eos':stopped,'truncated':not stopped,'prompt_tokens':len(ids),'shared_score_full_mask_checks':counts,'correctness_only':check,**quality(case,output)}
 finally:
  native.lib.oc_session_free(s)
  if peer:native.lib.oc_session_free(peer)
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['check','time']);p.add_argument('case');p.add_argument('round',type=int,nargs='?',default=0);a=p.parse_args()
 case=next(x for x in json.loads((R/'.build/inputs/relations_corpus.json').read_text())['cases'] if x['name']==a.case);prompt=json.loads((R/'.build/inputs/relations_prompts.json').read_text())[a.case];runtime=json.loads((R/'data/environment.json').read_text())['cpu'];v=json.loads((R/'.build/inputs/vocab_qwen.json').read_text());pieces={i:bytes(b) for i,b in v['tokens']}
 t=time.perf_counter_ns();native=Native(a.case);bind_ns=time.perf_counter_ns()-t;t=time.perf_counter_ns();llm=Llama(model_path=os.environ.get('ELISION_MODEL',runtime['model_path']),n_gpu_layers=0,offload_kqv=False,op_offload=False,n_ctx=2048,n_batch=128,n_ubatch=128,n_threads=4,n_threads_batch=4,use_mmap=True,verbose=False);load_ns=time.perf_counter_ns()-t
 llm.eval(llm.tokenize(b'JSON:',add_bos=False));llm.reset();print(json.dumps({'kind':'setup','bind_vocabulary_schema_import_ns':bind_ns,'model_load_ns':load_ns,'cpu_threads':4,'n_gpu_layers':0}),flush=True)
 try:
  if a.action=='check':print(json.dumps(run(llm,native,case,prompt,2003,0,pieces,True),ensure_ascii=False),flush=True)
  else:
   results=[]
   for mode in ([0,3] if a.round%2==0 else [3,0]):
    row=run(llm,native,case,prompt,[101,211,307,401,503][a.round],mode,pieces);row['round']=a.round;results.append(row);print(json.dumps(row,ensure_ascii=False),flush=True)
   assert results[0]['tokens']==results[1]['tokens'] and results[0]['output']==results[1]['output'],'paired generation divergence'
 finally:llm.close();native.close()
if __name__=='__main__':main()
