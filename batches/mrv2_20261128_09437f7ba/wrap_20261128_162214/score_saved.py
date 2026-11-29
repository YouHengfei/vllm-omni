# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Save seeded HTTP demos, align Whisper word timestamps to script, and compare against clone centroids."""
import difflib
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import requests
import soundfile as sf
from multispeaker_gen_enzh import EN, ZH, REFS, rdu
from multispeaker_demo import wavlm_embed, cos
from tests.helpers.runtime import OmniServer
from tests.helpers.stage_config import get_deploy_config_path

out=Path(__file__).parent/'demos'
refs=[*REFS.values(),Path('tests/assets/indextts2/ref_audio.wav'),Path('tests/assets/cosyvoice3/zero_shot_prompt.wav')]
turns=[*EN.values(),'I measured the wind in the valley before the sun rose above the ridge. The instruments were quiet until dawn.', 'Along the shore, the last boat returned to the harbor. We packed the maps and agreed to sail again tomorrow.']
cases={'A1':('en',turns[:2],[1,2],2),'A2':('zh',list(ZH.values()),[1,2],2),'B':('en',turns[:2],[1,2],1),'C':('en',turns,[1,2,3,4],4),'D':('en',turns,[3,1,4,2],2)}
def save(name,obj): (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
from scipy.signal import resample_poly
import whisper
asr=whisper.load_model('small',device='cuda');centroids=wavlm_embed([sf.read(out/f'clone{i+1}.wav',dtype='float32')[0] for i in range(4)])
for name,(lang,texts,ids,n) in cases.items():
    wave,sr=sf.read(out/(name+'.wav'),dtype='float32'); transcript=asr.transcribe(resample_poly(wave,2,3).astype(np.float32),language=lang,word_timestamps=True,verbose=False);words=[w for s in transcript['segments'] for w in s['words']];save(name+'.words.json',words)
    norm=lambda s: ''.join(c.lower() for c in s if c.isalnum());target=''.join(map(norm,texts));hyp='';times=[]
    for w in words:
        chars=norm(w['word']);hyp+=chars;times += [w['start']] * len(chars)
    align=difflib.SequenceMatcher(None,target,hyp,autojunk=False);matched={a+k:b+k for a,b,l in align.get_matching_blocks() for k in range(l)};limits=[0.];pos=0
    for text in texts[:-1]:
        pos+=len(norm(text));near=min(matched,key=lambda i:abs(i-pos));limits.append(times[matched[near]])
    limits.append(len(wave)/sr);rows=[]
    for i,(a,b) in enumerate(zip(limits,limits[1:])):
        segment=wave[int((a+(.5 if i else 0))*sr):int((b-(.5 if i+1<len(texts) else 0))*sr)];assert len(segment)>4000
        embedding=wavlm_embed([segment])[0];sim=[cos(embedding,c) for c in centroids];rows.append(dict(speaker=ids[i],expected_ref=i+1 if i<n else None,start=a,end=b,sim=sim,nearest=int(np.argmax(sim))+1))
    save(name+'.mapping.json',dict(alignment_ratio=align.ratio(),rows=rows,note='Nearest clone by mean-pooled WavLM cosine is a proxy, not proof of speaker identity. Unreferenced turns have no expected nearest clone.'));print(name,rows,flush=True)
