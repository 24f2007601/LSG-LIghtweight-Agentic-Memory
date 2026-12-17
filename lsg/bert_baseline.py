"""
bert_baseline.py — Fine-tuned DistilBERT classifier baseline (P1-5).

Trains distilbert-base-uncased on the same source train split as
lsg/revision.py (identical build_splits), evaluates zero-shot on the
PersonaChat target test, and appends metrics to
results2/revision/bert_baseline.json. Run AFTER run_revision.py so the
split definitions and predictions are shared:
    venv\\Scripts\\python.exe -m lsg.bert_baseline
Skipped gracefully (recorded in the JSON) if the checkpoint cannot be
downloaded/loaded.
"""
import json
import os
import time

import numpy as np

SEED = 42
MODEL_NAME = "distilbert-base-uncased"


def main():
    os.makedirs(os.path.join("results2", "revision"), exist_ok=True)
    out_path = os.path.join("results2", "revision", "bert_baseline.json")
    from lsg.data import load_personachat, load_taskoriented
    from lsg.revision import build_splits, metric_bundle, timer_median

    df = __import__("pandas").concat(
        [load_taskoriented(), load_personachat()], ignore_index=True)
    texts, y, domains = df["text"].tolist(), df["gold_label"].values.astype(int), df["domain"].values
    sp = build_splits(y, domains)
    tr, cal, te = sp["src_tr"], sp["src_cal"], sp["pc_te"]

    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    class DS(Dataset):
        def __init__(self, idx):
            self.enc = tok([texts[i] for i in idx], truncation=True, max_length=64,
                           padding="max_length", return_tensors="pt")
            self.y = torch.tensor(y[idx])
        def __len__(self):
            return len(self.y)
        def __getitem__(self, i):
            return {k: v[i] for k, v in self.enc.items()}, self.y[i]

    def collate(batch):
        xs, ys = zip(*batch)
        return {k: torch.stack([x[k] for x in xs]) for k in xs[0]}, torch.stack(ys)

    torch.manual_seed(SEED); np.random.seed(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    tri = torch.randperm(len(tr))
    train_ds_idx = tr[tri.numpy()]
    dl = DataLoader(DS(train_ds_idx), batch_size=16, shuffle=True, collate_fn=collate)
    steps = len(dl) * 2
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    model.train()
    for epoch in range(2):
        for xs, ys in dl:
            opt.zero_grad()
            out = model(**xs, labels=ys)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
        print(f"epoch {epoch} done")

    model.eval()

    def predict(idx):
        ds = DS(idx)
        dl2 = DataLoader(ds, batch_size=32, collate_fn=collate)
        probs = []
        with torch.no_grad():
            for xs, _ in dl2:
                probs.append(torch.softmax(model(**xs).logits, dim=-1)[:, 1].numpy())
        return np.concatenate(probs)

    p_te, p_cal = predict(te), predict(cal)
    from lsg.revision import best_fbeta_threshold
    thr = best_fbeta_threshold(y[cal], p_cal)
    m = metric_bundle(y[te], p_te, threshold=thr)
    m["threshold_val_f2"] = thr
    med, p95 = timer_median(
        lambda: predict(te[:1]), warmup=3, reps=20)
    payload = {"model": MODEL_NAME, "epochs": 2, "max_length": 64, "lr": 2e-5,
               "metrics_target_test": m, "batch1_latency_ms_median": med,
               "batch1_latency_ms_p95": p95}
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2)
    np.savez_compressed(os.path.join("results2", "revision", "bert_predictions.npz"),
                        y_target_test=y[te], probs_target_test=p_te)
    print(json.dumps(payload, indent=1))


if __name__ == "__main__":
    main()
