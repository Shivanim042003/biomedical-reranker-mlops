import argparse, json, random, time, os
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

D = "data/processed/"

def read(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

@torch.no_grad()
def evaluate(model, tok, dev, val, docs, hn, n, max_len, bs=64):
    model.eval()
    ranks = []
    for r in val[:n]:
        h = hn[str(r["id"])]
        negs = list(dict.fromkeys(h["neg_dense"] + h["neg_bm25"]))[:10]
        cands = [str(r["id"])] + negs
        scores = []
        for s in range(0, len(cands), bs):
            enc = tok([r["query"]] * len(cands[s:s + bs]), [docs[c] for c in cands[s:s + bs]],
                      truncation="only_second", max_length=max_len, padding=True, return_tensors="pt").to(dev)
            scores += model(**enc).logits.squeeze(-1).float().cpu().tolist()
        ranks.append(1 + sum(x > scores[0] for x in scores[1:]))
    ranks = np.array(ranks)
    return {"val_n": len(ranks), "top1": float((ranks == 1).mean()), "mrr": float((1 / ranks).mean())}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--negs", type=int, default=4)
    ap.add_argument("--msmarco", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--val_n", type=int, default=837)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--scores", default="results/llm_scores_v2_train.jsonl")
    ap.add_argument("--mode", choices=["hard", "clean", "soft"], default="soft")
    ap.add_argument("--clean_thr", type=float, default=2)
    a = ap.parse_args()

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device(a.device)

    docs = {str(r["id"]): (r["title"] or "") + ". " + (r["abstract"] or "") for r in read(D + "pubmed_sample.jsonl")}
    train, val = read(D + "pairs_v2c_train.jsonl"), read(D + "pairs_v2c_val.jsonl")
    hn = {r["id"]: r for r in read(D + "hardneg_v2_train.jsonl") + read(D + "hardneg_v2_val.jsonl")}

    sc = {str(r["id"]): r for r in read(a.scores)}
    ex = []
    for r in train:
        s = sc.get(str(r["id"]))
        if s is None or s["gold"] is None:
            continue
        q, gd = r["query"], docs[str(r["id"])]
        negs = list(s["negs"].items())
        if a.mode == "soft":
            ex.append((q, gd, s["gold"] / 3.0))
            for n, v in negs:
                ex.append((q, docs[n], v / 3.0))
        else:
            ex.append((q, gd, 1.0))
            for n, v in negs:
                if a.mode == "clean" and v >= a.clean_thr:
                    continue
                ex.append((q, docs[n], 0.0))
    rng.shuffle(ex)
    print("training pairs:", len(ex), "positives:", int(sum(e[2] for e in ex)))

    tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForSequenceClassification.from_pretrained(a.base, num_labels=1).to(dev)

    def collate(b):
        enc = tok([x[0] for x in b], [x[1] for x in b], truncation="only_second",
                  max_length=a.max_len, padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([x[2] for x in b], dtype=torch.float32)
        return enc

    dl = DataLoader(ex, batch_size=a.bs, shuffle=True, collate_fn=collate,
                    generator=torch.Generator().manual_seed(a.seed))
    total = a.max_steps or len(dl) * a.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    lossf = torch.nn.BCEWithLogitsLoss()

    out = {"args": vars(a), "before": evaluate(model, tok, dev, val, docs, hn, a.val_n, a.max_len), "loss": []}
    print("before:", out["before"])
    step, t0, run = 0, time.time(), []
    model.train()
    for ep in range(a.epochs):
        for b in dl:
            b = {k: v.to(dev) for k, v in b.items()}
            y = b.pop("labels")
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logit = model(**b).logits.squeeze(-1)
            loss = lossf(logit.float(), y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            run.append(loss.item()); step += 1
            if step % 100 == 0 or step == 1:
                out["loss"].append([step, float(np.mean(run))]); run = []
                print("step", step, "/", total, "loss %.4f" % out["loss"][-1][1], "%ds" % (time.time() - t0), flush=True)
            if step >= total: break
        if step >= total: break
    out["train_seconds"] = round(time.time() - t0)
    out["after"] = evaluate(model, tok, dev, val, docs, hn, a.val_n, a.max_len)
    print("after:", out["after"])
    os.makedirs("models/" + a.tag, exist_ok=True)
    model.save_pretrained("models/" + a.tag); tok.save_pretrained("models/" + a.tag)
    json.dump(out, open("results/train_%s.json" % a.tag, "w"), indent=1)

main()
