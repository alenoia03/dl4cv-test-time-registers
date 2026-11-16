"""Reads the register-neuron set released by Jiang et al. for OpenCLIP ViT-B/16 (HuggingFace model amildravid4292/clip-vitb16-test-time-registers).
The set is stored in the weights file as the key 'neuron_dict' of the state dict, so the remote model code (which needs transformers==4.45.1) is not run.
Writes authors_openclipB_released.json: {"layer": [neuron indices]}  (layer 0-based, index in the 3072 post-GELU MLP hidden units = input of c_proj).
Usage (Colab):  !pip -q install huggingface_hub safetensors   then   !python extract_released_neurons.py
Result of the run of 11 Nov 2026: {"5": [599, 1869, 1419, 846], "4": [1468, 2028, 2053, 2027], "3": [1074, 763]} (10 neurons)."""
import json, os, glob, torch
from huggingface_hub import snapshot_download
d = snapshot_download('amildravid4292/clip-vitb16-test-time-registers')
for f in sorted(os.listdir(d)): print(f, os.path.getsize(os.path.join(d, f)))

nd, nrt = None, None
for f in sorted(glob.glob(d + '/*.bin') + glob.glob(d + '/*.pt') + glob.glob(d + '/*.pth')):
    sd = torch.load(f, map_location='cpu', weights_only=True)
    print(f, type(sd), list(sd)[:4] if isinstance(sd, dict) else '')
    if isinstance(sd, dict) and 'neuron_dict' in sd:
        nd, nrt = sd['neuron_dict'], sd.get('num_register_tokens'); break
if nd is None:
    from safetensors.torch import load_file
    for f in sorted(glob.glob(d + '/*.safetensors')):
        sd = load_file(f)
        print(f, [k for k in sd if 'neuron' in k or 'register' in k][:10])

assert nd is not None, 'neuron_dict not found: see the file list and keys printed above'
print(type(nd), '| num_register_tokens =', nrt)
print(repr(nd)[:300])
pairs = []
if isinstance(nd, dict):
    for l, v in nd.items():
        v = v.flatten().tolist() if hasattr(v, 'tolist') else list(v)
        pairs += [(int(l), int(n)) for n in v]
else:
    pairs = [(int(l), int(n)) for l, n in nd]
out = {}
for l, n in pairs:
    out.setdefault(str(l), []).append(n)
print('layers', sorted(map(int, out)), '| per layer', {l: len(v) for l, v in sorted(out.items(), key=lambda t: int(t[0]))},
      '| total', len(pairs), 'unique', len(set(pairs)), '| max index', max(n for _, n in pairs), '(expected < 3072)')
json.dump(out, open('authors_openclipB_released.json', 'w'))
