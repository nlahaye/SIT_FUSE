import sys, shutil, tempfile, torch, yaml
ck, ms = sys.argv[1], sys.argv[2]
ms = int(ms) if ms.isdigit() else int(yaml.safe_load(open(ms))["cluster"]["heir"]["training"]["min_samples"])
tmp = tempfile.mktemp(suffix=".ckpt"); shutil.copy(ck, tmp)          # file is rewritten after every head
sd = torch.load(tmp, map_location="cpu", weights_only=False)
lab = sd["labels"]; done = set(sd.get("1", {}))
n = {k: len(v) for k, v in lab.items()}
elig = [k for k in n if n[k] >= ms]
left = [k for k in elig if k not in done]
print(f"tier-1 clusters {len(n)} | heads to train (>= {ms} samples) {len(elig)} | trained {len([k for k in elig if k in done])} | remaining {len(left)}")
print("remaining samples:", sum(n[k] for k in left), "| skipped (< min_samples):", len(n) - len(elig))







