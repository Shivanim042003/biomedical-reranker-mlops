import argparse, json, random, time, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from sentence_transformers import InputExample
from sentence_transformers.cross_encoder import CrossEncoder

D = "data/processed/"

def read(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
ap.add_argument("--tag", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--negs", type=int, default=4)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--max_len", type=int, default=256)
a = ap.parse_args()

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
rng = random.Random(a.seed)
docs = {str(r["id"]): (r["title"] or "") + ". " + (r["abstract"] or "") for r in read(D + "pubmed_sample.jsonl")}
train = read(D + "pairs_v1c_train.jsonl")
hn = {r["id"]: r for r in read(D + "hardneg_v1_train.jsonl") + read(D + "hardneg_v1_val.jsonl")}

ex = []
for r in train:
    h = hn[str(r["id"])]
    pool = list(dict.fromkeys(h["neg_bm25"] + h["neg_dense"]))
    ex.append((r["query"], docs[str(r["id"])], 1.0))
    for n in rng.sample(pool, min(a.negs, len(pool))):
        ex.append((r["query"], docs[n], 0.0))
rng.shuffle(ex)
examples = [InputExample(texts=[q, p], label=y) for q, p, y in ex]
print("training pairs:", len(examples))

dl = DataLoader(examples, batch_size=a.bs, shuffle=True, generator=torch.Generator().manual_seed(a.seed))
total = len(dl) * a.epochs
model = CrossEncoder(a.base, num_labels=1, max_length=a.max_len)
t0 = time.time()
model.fit(train_dataloader=dl, epochs=a.epochs, warmup_steps=int(0.1 * total),
          optimizer_params={"lr": a.lr}, weight_decay=0.01, use_amp=torch.cuda.is_available())
secs = round(time.time() - t0)
os.makedirs("models/" + a.tag, exist_ok=True)
model.save("models/" + a.tag)
json.dump({"args": vars(a), "train_seconds": secs, "steps": total}, open("results/train_%s.json" % a.tag, "w"), indent=1)
print("saved models/%s in %ds" % (a.tag, secs))
