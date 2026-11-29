# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""RFC #9387: reusable HTTP transport per worker; timed region excludes reference encoding and warmup."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import io
import json
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import soundfile as sf
from eval_online_seedtts import load_items, ref_data_url, session
import online_mem_probe as mem
from tests.helpers.runtime import OmniServer
from tests.helpers.stage_config import get_deploy_config_path

out=Path(__file__).parent
model=os.environ['VIBEVOICE_MODEL']
port=int(os.environ['PORT'])
gpu=int(os.environ['CUDA_VISIBLE_DEVICES'])
clock=time.monotonic
clients=threading.local()

def run_one(item,stream):
    utt,text,ref=item
    p={'input':text,'model':model,'ref_audio':ref,'max_new_tokens':2048,'seed':0,'response_format':'wav'}
    if stream:p.update(stream=True,response_format='pcm',stream_format='audio')
    if not hasattr(clients,'session'): clients.session=session()
    t=clock();first=audible=None;raw=bytearray()
    try:
        with clients.session.post(f'http://127.0.0.1:{port}/v1/audio/speech',json=p,stream=True,timeout=600) as r:
            r.raise_for_status(); last=0
            for chunk in r.iter_content(8192):
                if not chunk:continue
                now=clock()-t
                if first is None:first=now
                raw.extend(chunk);end=len(raw)//2*2
                if stream and audible is None and end>last:
                    pcm=np.frombuffer(raw[last:end],dtype='<i2').astype(np.int32)
                    if np.max(np.abs(pcm))>32:audible=now
                    last=end
            wall=clock()-t
            if stream: n=len(raw)//2;assert len(raw)%2==0 and audible is not None
            else:
                a,sr=sf.read(io.BytesIO(raw),dtype='int16');assert sr==24000 and a.ndim==1 and np.max(np.abs(a.astype(np.int32)))>32;n=len(a);audible=wall
            assert n>0 and n%3200==0
            return dict(utt=utt,seconds=n/24000,wall=wall,rtf=wall/(n/24000),first_ms=first*1000,playable_ms=audible*1000,truncated=r.headers.get('X-Audio-Truncated'))
    except Exception as ex:return dict(utt=utt,error=repr(ex))

def stats(values):return dict(mean=float(np.mean(values)),**{f'p{p}':float(np.percentile(values,p)) for p in [50,95,99]})

def perf():
    items=[(u,t,ref_data_url(w)) for u,w,t in load_items(Path('/SharedData/youhf/dataset/Seed-TTS-Eval/en'),32,0)]
    with OmniServer(model,['--deploy-config',get_deploy_config_path('vibevoice.yaml'),'--disable-log-stats'],port=port) as server:
        m=mem.MemSampler(gpu,lambda:server.proc.pid);m.start()
        try:
            for stream in [False,True]:
                for item in items[:3]:assert 'error' not in run_one(item,stream)
                for c in (1,4,16):
                    t=clock()
                    with ThreadPoolExecutor(c) as pool: result=list(pool.map(partial(run_one,stream=stream),items))
                    end=clock();ok=[r for r in result if 'error' not in r]; summary=dict(mode='pcm' if stream else 'wav',concurrency=c,failures=len(result)-len(ok),wall=end-t,peak_mib=mem.phase_stats(m.samples,t,end)['peak_mib']);
                    if ok:summary.update(rtf=stats([r['rtf'] for r in ok]),first_ms=stats([r['first_ms'] for r in ok]),playable_ms=stats([r['playable_ms'] for r in ok]),audio_s_per_s=sum(r['seconds'] for r in ok)/(end-t),req_per_s=len(ok)/(end-t))
                    print(json.dumps(summary),flush=True);(out/f'perf_{stream}_{c}.json').write_text(json.dumps(dict(summary=summary,rows=result),indent=2));assert len(ok)==32
        finally:m.stop()

if __name__=='__main__':
    if sys.argv[1:] == ['perf']: perf()
    else:
        mem.MODEL=model;mem.OmniServer=partial(OmniServer,port=port);mem.main()
