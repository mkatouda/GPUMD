import json, statistics as st, subprocess, sys
S='/tmp/claude-1001/-home-katouda-work-dielectric-response-pj-GPUMD/a2d6f2ee-fb20-4657-97db-6fe904efc233/scratchpad/d3zero_perf'
BASE='/home/katouda/work/dielectric-response_pj/merge-baseline-wt/src/gpumd'
NEW='/home/katouda/work/dielectric-response_pj/merge-upstream-wt/src/gpumd'
PY='/home/katouda/miniforge3/envs/py312-gpumd/bin/python'
def util():
    o=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout
    return int(o.split()[0])
cfg={'base_bj':(BASE,''),'new_bj':(NEW,''),'new_zero':(NEW,'zero')}
res={}
for x in sys.argv[1].split(','):
    u=util(); print(x,'nvidia-smi util before',u,flush=True)
    if u>5: print('GPU BUSY'); sys.exit(1)
    r={k:[] for k in cfg}; ker={k:{} for k in cfg}; utils=[u]
    for rep in range(3):
        for k,(b,d) in cfg.items():
            out=f'{S}/tmp_{x}.json'
            subprocess.run([PY,'-I',f'{S}/bench.py',b,f'{S}/xyz/{x}.xyz',S,'--steps','300','--damp',d,'--json',out],capture_output=True,text=True)
            j=json.load(open(out)); r[k].append(j['d3_total_ms_median'])
            for kn,v in j['kernels'].items(): ker[k].setdefault(kn,[]).append(v['median_ms'])
        utils.append(util())
    res[x]=dict(runs=r,median={k:st.median(v) for k,v in r.items()},kernels={k:{a:st.median(b) for a,b in v.items()} for k,v in ker.items()},util=utils)
    m=res[x]['median']
    print(x,{k:round(v,4) for k,v in m.items()},'bj ratio %.3f zero/bj %.3f'%(m['new_bj']/m['base_bj'],m['new_zero']/m['new_bj']),'runs',{k:[round(a,3) for a in v] for k,v in r.items()},'util',utils,flush=True)
json.dump(res,open(f'{S}/res_merged_{sys.argv[1]}.json','w'),indent=1)
