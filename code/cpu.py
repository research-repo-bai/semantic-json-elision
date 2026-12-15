import argparse
import ctypes as C
import json
import os
from pathlib import Path
import time

import numpy as np
from llama_cpp import Llama

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
INPUTS=json.loads((ROOT/'.build/inputs/requests.json').read_text())
RUNTIME=json.loads((ROOT/'data/environment.json').read_text())['cpu']
RUNTIME['model_path']=os.environ.get('ELISION_MODEL',RUNTIME['model_path'])
WIDTH=RUNTIME['n_vocab'];EOS=RUNTIME['eos']
MASK_BYTES=((WIDTH+31)//32)*4

class Native:
    def __init__(self):
        self.lib=C.CDLL(str(ROOT/'.build/target/release/libelision_runtime.dylib'))
        signatures={
            'mf_last_error':([],C.c_char_p),
            'mf_engine_new':([C.c_void_p,C.c_size_t],C.c_void_p),
            'mf_bound_new':([C.c_void_p,C.c_void_p,C.c_size_t],C.c_void_p),
            'mf_session_new':([C.c_void_p,C.c_uint8],C.c_void_p),
            'mf_mask':([C.c_void_p,C.c_void_p,C.c_size_t],C.c_int32),
            'mf_advance':([C.c_void_p,C.c_uint32],C.c_int32),
            'mf_info':([C.c_void_p,C.c_void_p],C.c_int32),
            'mf_session_free':([C.c_void_p],None),
            'mf_bound_free':([C.c_void_p],None),
            'mf_engine_free':([C.c_void_p],None)}
        for name,(args,result) in signatures.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=result
        raw=(ROOT/'.build/inputs/vocab_qwen.json').read_bytes()
        self.engine=self.lib.mf_engine_new(raw,len(raw));self.require(self.engine)
    def require(self,value):
        if not value:raise RuntimeError(self.lib.mf_last_error().decode())
        return value
    def status(self,value):
        if value!=0:raise RuntimeError(self.lib.mf_last_error().decode())
    def bind(self,schema):
        raw=json.dumps(schema,separators=(',',':')).encode()
        return self.require(self.lib.mf_bound_new(self.engine,raw,len(raw)))
    def session(self,bound,mode):return self.require(self.lib.mf_session_new(bound,mode))
    def mask(self,session,out):self.status(self.lib.mf_mask(session,out,len(out)))
    def advance(self,session,token):self.status(self.lib.mf_advance(session,int(token)))
    def info(self,session):
        out=(C.c_uint64*6)();self.status(self.lib.mf_info(session,out));return list(out)

def sample(logits,packed,rng):
    allowed=np.flatnonzero(np.unpackbits(np.ctypeslib.as_array(packed),bitorder='little')[:WIDTH])
    if not len(allowed):raise RuntimeError('empty native mask')
    scores=np.asarray(logits[allowed],dtype=np.float64)/INPUTS['sampling']['temperature']
    if not np.isfinite(scores).all():raise RuntimeError('nonfinite model scores')
    k=min(INPUTS['sampling']['top_k'],len(allowed))
    if k<len(allowed):
        index=np.argpartition(scores,-k)[-k:];allowed=allowed[index];scores=scores[index]
    order=np.lexsort((allowed,-scores));allowed=allowed[order];scores=scores[order]
    probabilities=np.exp(scores-scores.max());probabilities/=probabilities.sum()
    count=min(len(allowed),int(np.searchsorted(np.cumsum(probabilities),INPUTS['sampling']['top_p']))+1)
    probabilities=probabilities[:count];probabilities/=probabilities.sum()
    return int(rng.choice(allowed[:count],p=probabilities))

def run(llm,native,bound,case,seed,mode,token_bytes,check=False):
    rng=np.random.default_rng(seed)
    packed=(C.c_uint8*MASK_BYTES)();other=(C.c_uint8*MASK_BYTES)()
    tokens=[];parts=[];mask_checks=0
    timing={name:0 for name in ['prefill_ns','forward_ns','mask_ns','sampling_bridge_ns','advance_ns']}
    began=time.perf_counter_ns()
    session=native.session(bound,mode)
    peer=native.session(bound,3 if mode==0 else 0) if check else None
    try:
        llm.reset()
        prompt_ids=llm.tokenize(case['prompt'].encode(),add_bos=False,special=True)
        assert len(prompt_ids)+INPUTS['max_new_tokens']<=INPUTS['n_ctx']
        started=time.perf_counter_ns();llm.eval(prompt_ids);timing['prefill_ns']=time.perf_counter_ns()-started
        stopped=False
        for step in range(INPUTS['max_new_tokens']):
            logits=np.ctypeslib.as_array(llm._ctx.get_logits(),shape=(WIDTH,))
            started=time.perf_counter_ns();native.mask(session,packed);timing['mask_ns']+=time.perf_counter_ns()-started
            if peer is not None:
                native.mask(peer,other)
                assert bytes(packed)==bytes(other),f'mask parity {case["name"]}:{step}'
                assert native.info(session)[1:3]==native.info(peer)[1:3],f'retention {case["name"]}:{step}'
                mask_checks+=1
            started=time.perf_counter_ns();token=sample(logits,packed,rng);timing['sampling_bridge_ns']+=time.perf_counter_ns()-started
            started=time.perf_counter_ns();native.advance(session,token);timing['advance_ns']+=time.perf_counter_ns()-started
            if peer is not None:native.advance(peer,token)
            tokens.append(token)
            if token==EOS:stopped=True;break
            parts.append(token_bytes[token])
            started=time.perf_counter_ns();llm.eval([token]);timing['forward_ns']+=time.perf_counter_ns()-started
        raw=b''.join(parts)
        output=raw.decode('utf-8',errors='replace')
        total=time.perf_counter_ns()-began
        info=native.info(session)
        assert bool(info[4])==stopped
        if peer is not None:assert native.info(peer)[4:]==info[4:]
        try:
            value=json.loads(output)
            unique=isinstance(value,list) and len({json.dumps(v,sort_keys=True,separators=(',',':')) for v in value})==len(value)
            valid=True;expected=value==case['expected_value_posthoc_only']
        except (ValueError,TypeError):valid=unique=expected=False
        return {'case':case['name'],'repo':case['repo'],'projection':case['projection'],'seed':seed,
                'arm':'upstream_off' if mode==0 else 'compatible_on','total_ns':total,**timing,
                'residual_ns':total-sum(timing.values()),'prompt_tokens':len(prompt_ids),'new_tokens':len(tokens),
                'token_ids':tokens,'output':output,'stopped_at_eos':stopped,'truncated':not stopped,
                'json_parse_ok':valid,'unique_items':unique,'expected_match':expected,
                'selected_masks':info[0],'retained_session_bytes':info[1],'peak_session_bytes':info[2],
                'shared_score_mask_checks':mask_checks,'correctness_only':check}
    finally:
        native.lib.mf_session_free(session)
        if peer:native.lib.mf_session_free(peer)

