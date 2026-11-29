#!/usr/bin/env bash
set -euo pipefail

WT="/SharedData/youhf/omni_tts/wt/pr9105_rebase_retest"
OUT="/SharedData/youhf/omni_tts/vllm-omni/local_tests/pr9105_rebase_retest/results/final_ci_recipe_20261129"
mkdir -p "$OUT/recipe_user_test"
cd "$OUT/recipe_user_test"

export PATH="$WT/.venv-pr9105/bin:$PATH"
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export NO_PROXY="localhost,127.0.0.1"
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0

echo "=== [1/2] OFFLINE RECIPE TEST (verbatim from recipes/Microsoft/VibeVoice-1.5B-H100.md) ==="
cp "$WT/tests/assets/qwen3_tts/clone_2.wav" "$OUT/recipe_user_test/reference.wav"

cat > offline_recipe.py <<'PY'
import numpy as np
import soundfile as sf
import torch
from vllm import SamplingParams

from vllm_omni.entrypoints.omni import Omni
from vllm_omni.model_executor.models.vibevoice.prompt import render_vibevoice_prompt


def main() -> None:
    prompt_ref = {
        "prompt": render_vibevoice_prompt("Hello from VibeVoice."),
        "multi_modal_data": {"audio": sf.read("reference.wav", dtype="float32")},  # (waveform, sample_rate)
    }
    prompt_noref = {"prompt": render_vibevoice_prompt("Hello from VibeVoice.", reference=False)}

    omni = Omni(model="vibevoice/VibeVoice-1.5B-hf")  # loads vllm_omni/deploy/vibevoice.yaml
    try:
        for name, prompt in [("out.wav", prompt_ref), ("out_noref.wav", prompt_noref)]:
            output = omni.generate([prompt], [SamplingParams(max_tokens=2048)])[0].outputs[0]
            mm = output.multimodal_output
            audio = mm.get("audio")
            if audio is None:
                audio = mm.get("model_outputs")
            if audio is None:
                raise RuntimeError(f"VibeVoice returned no audio for {name}.")
            if isinstance(audio, list):
                if not audio:
                    raise RuntimeError(f"VibeVoice returned empty audio for {name}.")
                audio = torch.cat([torch.as_tensor(chunk).reshape(-1) for chunk in audio])
            else:
                audio = torch.as_tensor(audio).reshape(-1)
            arr = audio.detach().cpu().numpy()
            assert arr.ndim == 1 and arr.size > 0 and np.isfinite(arr).all(), f"Bad audio {name}: shape={arr.shape}"
            assert arr.size % 3200 == 0, f"Sample count {arr.size} not multiple of 3200"
            sf.write(name, arr, 24000)
            data, sr = sf.read(name, dtype="float32")
            print(f"OFFLINE OK: {name} sr={sr} samples={len(data)} dur={len(data)/sr:.2f}s peak={float(np.max(np.abs(data))):.4f}")
    finally:
        omni.close()


if __name__ == "__main__":
    main()
PY
python offline_recipe.py

echo "=== [2/2] ONLINE RECIPE TEST (verbatim vllm serve + curl + documented features) ==="
vllm serve vibevoice/VibeVoice-1.5B-hf --omni --port 8091 > "$OUT/recipe_user_test/server.log" 2>&1 &
SERVER_PID=$!
cleanup() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        for _ in $(seq 1 30); do
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        kill -9 "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "Waiting for server PID=$SERVER_PID on port 8091..."
READY=0
for i in $(seq 1 180); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "Server exited early! Tail of server.log:"
        tail -n 60 "$OUT/recipe_user_test/server.log"
        exit 1
    fi
    if curl -sf http://localhost:8091/health >/dev/null 2>&1; then
        READY=1
        echo "Server ready after ${i}s"
        break
    fi
    sleep 1
done
if [ "$READY" -ne 1 ]; then
    echo "Timed out waiting for server! Tail of server.log:"
    tail -n 60 "$OUT/recipe_user_test/server.log"
    exit 1
fi

# 1. Exact recipe curl: non-streaming WAV no-reference
curl -sS -D headers_nonstream.txt -o out_online.wav \
  http://localhost:8091/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"vibevoice/VibeVoice-1.5B-hf","input":"Hello from VibeVoice.","response_format":"wav","max_new_tokens":512}'

# 2. Exact recipe curl: SSE streaming PCM
curl -sS -N -D headers_sse.txt -o sse_out.txt \
  http://localhost:8091/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"vibevoice/VibeVoice-1.5B-hf","input":"Hello from VibeVoice.","stream":true,"response_format":"pcm","max_new_tokens":512}'

# 3. Raw PCM and WAV audio streams
curl -sS -D headers_raw_pcm.txt -o raw_stream.pcm \
  http://localhost:8091/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"vibevoice/VibeVoice-1.5B-hf","input":"Hello from VibeVoice.","stream":true,"stream_format":"audio","response_format":"pcm","max_new_tokens":512}'

curl -sS -D headers_raw_wav.txt -o raw_stream.wav \
  http://localhost:8091/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"vibevoice/VibeVoice-1.5B-hf","input":"Hello from VibeVoice.","stream":true,"stream_format":"audio","response_format":"wav","max_new_tokens":512}'

# 4-8. Verify outputs + multi-speaker + voice upload + seed + truncation + negative matrix
python - <<'PY'
import base64
import hashlib
import json
import struct
import urllib.error
import urllib.request
from pathlib import Path
import numpy as np
import soundfile as sf

def parse_headers(path):
    lines = Path(path).read_text().splitlines()
    status = int(lines[0].split()[1])
    hdrs = {}
    for l in lines[1:]:
        if ":" in l:
            k, v = l.split(":", 1)
            hdrs[k.strip().lower()] = v.strip()
    return status, hdrs

# Verify 1: Non-streaming WAV
st, hdrs = parse_headers("headers_nonstream.txt")
assert st == 200, f"nonstream status {st}"
data, sr = sf.read("out_online.wav", dtype="float32")
assert sr == 24000 and data.ndim == 1 and len(data) > 0 and np.isfinite(data).all()
assert hdrs.get("x-audio-sample-rate") == "24000", hdrs
assert hdrs.get("x-audio-channels") == "1", hdrs
assert hdrs.get("x-audio-truncated") == "false", hdrs
assert float(hdrs.get("x-audio-duration-seconds", "0")) > 0, hdrs
assert int(hdrs.get("x-vllm-omni-output-tokens", "0")) > 0, hdrs
print(f"CHECK 1 PASS (non-streaming WAV): dur={len(data)/sr:.2f}s out_tok={hdrs['x-vllm-omni-output-tokens']} truncated={hdrs['x-audio-truncated']}")

# Verify 2: SSE PCM
st, hdrs = parse_headers("headers_sse.txt")
assert st == 200, f"sse status {st}"
deltas, done_ev = [], None
for line in Path("sse_out.txt").read_text().splitlines():
    if line.startswith("data: "):
        ev = json.loads(line[6:])
        if ev.get("type") == "speech.audio.delta":
            deltas.append(ev)
        elif ev.get("type") == "speech.audio.done":
            done_ev = ev
assert len(deltas) > 0 and done_ev is not None, f"SSE deltas={len(deltas)} done={done_ev}"
pcm_bytes = b"".join(base64.b64decode(d["audio"]) for d in deltas)
assert len(pcm_bytes) > 0 and len(pcm_bytes) % 2 == 0
assert done_ev["usage"]["output_tokens"] > 0 and done_ev["duration"] > 0 and done_ev["truncated"] is False
print(f"CHECK 2 PASS (SSE PCM): deltas={len(deltas)} pcm_bytes={len(pcm_bytes)} dur={done_ev['duration']}s out_tok={done_ev['usage']['output_tokens']} truncated={done_ev['truncated']}")

# Verify 3: Raw audio streams (PCM + WAV)
st, hdrs = parse_headers("headers_raw_pcm.txt")
assert st == 200 and len(Path("raw_stream.pcm").read_bytes()) > 0
st, hdrs = parse_headers("headers_raw_wav.txt")
wav_raw = Path("raw_stream.wav").read_bytes()
assert st == 200 and wav_raw[:4] == b"RIFF" and wav_raw[8:12] == b"WAVE" and len(wav_raw) > 44
riff_size = struct.unpack("<I", wav_raw[4:8])[0]
assert riff_size == 0xFFFFFFFF, f"Expected streaming WAV placeholder size, got {hex(riff_size)}"
print(f"CHECK 3 PASS (raw audio stream): pcm_bytes={len(Path('raw_stream.pcm').read_bytes())} wav_bytes={len(wav_raw)} riff_size=0x{riff_size:08x}")

def post_json(url, payload):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()

ref_b64 = "data:audio/wav;base64," + base64.b64encode(Path("reference.wav").read_bytes()).decode()

# Check 4: Multi-speaker dialogue (partial refs & 2 refs)
for label, refs in [("partial_1ref", [ref_b64]), ("full_2ref", [ref_b64, ref_b64])]:
    st, hdrs, body = post_json("http://localhost:8091/v1/audio/speech", {
        "model": "vibevoice/VibeVoice-1.5B-hf",
        "input": "Speaker 3: Hello.\nSpeaker 1: Welcome.\nSpeaker 3: Thank you.",
        "ref_audio": refs,
        "response_format": "wav",
        "max_new_tokens": 512,
    })
    assert st == 200, f"{label} failed: {st} {body[:200]}"
    p = Path(f"dialogue_{label}.wav")
    p.write_bytes(body)
    d, sr = sf.read(p, dtype="float32")
    assert sr == 24000 and len(d) > 0 and np.isfinite(d).all()
    print(f"CHECK 4 PASS (dialogue {label}): dur={len(d)/sr:.2f}s")

# Check 5: Upload / list / synthesize / delete voice
import subprocess
up = subprocess.run([
    "curl", "-sS", "-w", "\n%{http_code}", "-X", "POST",
    "http://localhost:8091/v1/audio/voices",
    "-F", "audio_sample=@reference.wav",
    "-F", "consent=recipe-user-test",
    "-F", "name=recipe_test_voice",
], check=True, capture_output=True, text=True)
body_txt, code_txt = up.stdout.rsplit("\n", 1)
assert code_txt == "200", f"upload failed {code_txt}: {body_txt}"
voices_resp = json.loads(urllib.request.urlopen("http://localhost:8091/v1/audio/voices", timeout=30).read())
assert "recipe_test_voice" in voices_resp["voices"], voices_resp
st, hdrs, body = post_json("http://localhost:8091/v1/audio/speech", {
    "model": "vibevoice/VibeVoice-1.5B-hf",
    "input": "Hello using an uploaded voice.",
    "voice": "recipe_test_voice",
    "response_format": "wav",
    "max_new_tokens": 512,
})
assert st == 200 and len(body) > 44, f"uploaded voice synth failed: {st} {body[:200]}"
del_req = urllib.request.Request("http://localhost:8091/v1/audio/voices/recipe_test_voice", method="DELETE")
with urllib.request.urlopen(del_req, timeout=30) as resp:
    assert resp.status == 200
print("CHECK 5 PASS (voice upload/list/synth/delete)")

# Check 6: Request-level seed reproducibility
hashes = []
for i in range(2):
    st, hdrs, body = post_json("http://localhost:8091/v1/audio/speech", {
        "model": "vibevoice/VibeVoice-1.5B-hf",
        "input": "Seed check for VibeVoice.",
        "ref_audio": ref_b64,
        "seed": 42,
        "response_format": "wav",
        "max_new_tokens": 256,
    })
    assert st == 200, f"seed {i} failed: {st}"
    hashes.append(hashlib.sha256(body).hexdigest())
assert hashes[0] == hashes[1], f"Seed mismatch: {hashes}"
print(f"CHECK 6 PASS (seed=42 bit-identical WAV): sha256={hashes[0][:16]}...")

# Check 7: Truncation flags (non-streaming + SSE)
st, hdrs, body = post_json("http://localhost:8091/v1/audio/speech", {
    "model": "vibevoice/VibeVoice-1.5B-hf",
    "input": "This sentence is intentionally much longer than five audio tokens so it must truncate cleanly.",
    "response_format": "wav",
    "max_new_tokens": 5,
})
assert st == 200 and hdrs.get("x-audio-truncated") == "true", f"trunc nonstream: {st} {hdrs}"
st, hdrs, body = post_json("http://localhost:8091/v1/audio/speech", {
    "model": "vibevoice/VibeVoice-1.5B-hf",
    "input": "This sentence is intentionally much longer than five audio tokens so it must truncate cleanly.",
    "stream": True,
    "response_format": "pcm",
    "max_new_tokens": 5,
})
assert st == 200
done_evs = [json.loads(l[6:]) for l in body.decode().splitlines() if l.startswith("data: ") and '"speech.audio.done"' in l]
assert len(done_evs) == 1 and done_evs[0].get("truncated") is True, done_evs
print("CHECK 7 PASS (truncation reporting: non-streaming X-Audio-Truncated=true & SSE truncated=true)")

# Check 8: Negative validations -> HTTP 400
neg_cases = [
    ("temperature", {"temperature": 0.7}),
    ("repetition_penalty", {"repetition_penalty": 1.1}),
    ("token_count", {"token_count": 10}),
    ("speed", {"speed": 1.5}),
    ("unknown_voice", {"voice": "nonexistent_voice_xyz"}),
]
for name, extra in neg_cases:
    payload = {"model": "vibevoice/VibeVoice-1.5B-hf", "input": "Hello.", **extra}
    st, _, body = post_json("http://localhost:8091/v1/audio/speech", payload)
    assert st == 400, f"Expected 400 for {name}, got {st}: {body[:200]}"
print(f"CHECK 8 PASS (negative matrix: {len(neg_cases)}/5 rejected with HTTP 400)")
PY

echo "ALL RECIPE USER TESTS PASSED!"
