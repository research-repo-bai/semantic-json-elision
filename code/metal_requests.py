import argparse
import copy
import json
from metal import BASE,ROOT,INPUTS,Metal,Model,Sessions,generate,CLOCK

CONFIGS=['metal_serial_B1','metal_overlap_B1','metal_overlap_B4','metal_serial_B4']
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['smoke','check','time']);p.add_argument('config',choices=CONFIGS);p.add_argument('selection');p.add_argument('--round',type=int,default=0,choices=range(10));p.add_argument('--arm',type=int,choices=[0,3]);a=p.parse_args()
    size=4 if a.config.endswith('B4') else 1;overlap='overlap' in a.config
    if a.action=='smoke':
        dev=INPUTS['cases'][0]
        cases=[dict(copy.deepcopy(dev),name='smoke_'+str(i)) for i in range(size)]
    elif size==4:cases=INPUTS['cases'][int(a.selection)*4:int(a.selection)*4+4];assert len(cases)==4
    else:cases=[next(c for c in INPUTS['cases'] if c['name']==a.selection)]
    seed=INPUTS['seeds'][a.round] if a.action=='time' else INPUTS['correctness_seed']
    start=CLOCK();metal=Metal();backend_setup=CLOCK()-start;model=None;sessions=None
    try:
        start=CLOCK();model=Model(metal,size);model_setup=CLOCK()-start
        start=CLOCK();sessions=Sessions(cases);native_setup=CLOCK()-start
        print(json.dumps({'kind':'setup','config':a.config,'backend_setup_ns':backend_setup,'model_setup_including_warmup_ns':model_setup,'native_vocabulary_schema_bind_ns':native_setup,**model.setup}),flush=True)
        results=[]
        for mode in ([a.arm] if a.arm is not None else [0,3] if a.round%2==0 else [3,0]):
            r=generate(model,sessions,cases,seed,mode,overlap,check=a.action!='time');r.update(config=a.config,round=a.round,selection=a.selection)
            print(json.dumps(r,ensure_ascii=False),flush=True);results.append(r)
        if len(results)==2:
            for x,y in zip(results[0]['requests'],results[1]['requests']):assert x['token_ids']==y['token_ids'] and x['output']==y['output'],f'paired divergence {x["case"]}'
        print(json.dumps({'kind':'paired_parity','status':'PASS','config':a.config,'cases':[c['name'] for c in cases],'seed':seed}),flush=True)
    finally:
        if sessions:sessions.close()
        if model:model.close()
        metal.close()
if __name__=='__main__':main()
