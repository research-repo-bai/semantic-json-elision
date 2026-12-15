import argparse
import importlib.util
import json
import os
from pathlib import Path
import time

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
spec=importlib.util.spec_from_file_location('request_core',ROOT/'code/cpu.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
core.INPUTS=json.loads((ROOT/'.build/inputs/requests.json').read_text())
core.RUNTIME=json.loads((ROOT/'data/environment.json').read_text())['cpu']
core.RUNTIME['model_path']=os.environ.get('ELISION_MODEL',core.RUNTIME['model_path'])

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['check','time']);p.add_argument('selection');p.add_argument('--round',type=int,choices=range(10));a=p.parse_args()
    started=time.perf_counter_ns();native=core.Native();setup=time.perf_counter_ns()-started
    vocab=json.loads((ROOT/'.build/inputs/vocab_qwen.json').read_text());pieces={i:bytes(b) for i,b in vocab['tokens']}
    started=time.perf_counter_ns()
    llm=core.Llama(model_path=core.RUNTIME['model_path'],n_gpu_layers=0,offload_kqv=False,op_offload=False,
                   n_ctx=2048,n_batch=128,n_ubatch=128,n_threads=4,n_threads_batch=4,use_mmap=True,verbose=False)
    load=time.perf_counter_ns()-started
    llm.reset();llm.eval(llm.tokenize(b'JSON value:',add_bos=False,special=False));llm.reset()
    print(json.dumps({'setup':'existing_cpu_model_and_native_engine','native_setup_ns':setup,'model_load_ns':load,'model_sha256':core.RUNTIME['model_sha256'],'n_ctx':2048,'n_threads':4,'n_gpu_layers':0,'offload_kqv':False,'op_offload':False}),flush=True)
    cases=[c for c in core.INPUTS['cases'] if a.selection=='all' or c['name']==a.selection];assert cases
    try:
        for case in cases:
            started=time.perf_counter_ns();bound=native.bind(case['schema']);bind=time.perf_counter_ns()-started
            try:
                if a.action=='check':
                    row=core.run(llm,native,bound,case,core.INPUTS['correctness_seed'],0,pieces,check=True)
                    row['common_schema_bind_ns']=bind;print(json.dumps(row,ensure_ascii=False),flush=True);continue
                rounds=[a.round] if a.round is not None else list(range(10))
                for r in rounds:
                    rows=[];seed=core.INPUTS['seeds'][r]
                    for mode in ([0,3] if r%2==0 else [3,0]):
                        row=core.run(llm,native,bound,case,seed,mode,pieces)
                        row.update(round=r,common_schema_bind_ns=bind);rows.append(row)
                        print(json.dumps(row,ensure_ascii=False),flush=True)
                    assert rows[0]['token_ids']==rows[1]['token_ids'],f'paired output divergence {case["name"]}:{seed}'
                    print(json.dumps({'paired_parity':'PASS','case':case['name'],'seed':seed,'round':r}),flush=True)
            finally:native.lib.mf_bound_free(bound)
    finally:llm.close();native.lib.mf_engine_free(native.engine)

if __name__=='__main__':main()
