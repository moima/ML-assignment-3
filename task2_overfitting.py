"""Task 2: overfitting analysis. Small CNN vs large CNN, an overfitting-onset
threshold, and two remedies (dropout, weight decay).
Usage: python task2_overfitting.py [--quick] [--epochs 40]
"""
import argparse, json, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--dropout", type=float, default=0.5)
ap.add_argument("--wd", type=float, default=5e-4)
ap.add_argument("--out", default="results_task2")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
EPOCHS = 3 if args.quick else args.epochs
set_seed(0)
dev = get_device(); print("device:", dev)
xtr, ytr, xte, yte = load_cifar(dev, quick=args.quick)
perm = torch.randperm(len(xtr), generator=torch.Generator().manual_seed(0)).to(dev)
nv = len(xtr) // 10
xva, yva, xtr, ytr = xtr[perm[:nv]], ytr[perm[:nv]], xtr[perm[nv:]], ytr[perm[nv:]]

# bn=False so that the only regularisers are the ones we add explicitly
SMALL = dict(channels=(16, 32, 64), fc=128, convs_per_block=1, bn=False)
LARGE = dict(channels=(64, 128, 256), fc=1024, convs_per_block=2, bn=False)
RUNS = {
    "small":          (SMALL, dict(dropout=0.0), 0.0),
    "large":          (LARGE, dict(dropout=0.0), 0.0),
    "large+dropout":  (LARGE, dict(dropout=args.dropout), 0.0),
    "large+wd":       (LARGE, dict(dropout=0.0), args.wd),
}

# ---------------- computational definition of the onset of overfitting -------------
def overfit_onset(val_loss, delta=0.02, patience=3):
    """Criterion A: epoch e* = argmin of the val loss, declared 'overfitting began'
    once val loss stays > (1+delta) * min(val loss so far) for `patience` consecutive
    epochs. Returns (e_star, trigger_epoch) 1-indexed; (None, None) if never triggered."""
    best, best_ep, cnt = np.inf, 0, 0
    for ep, v in enumerate(val_loss):
        if v < best:
            best, best_ep, cnt = v, ep, 0
        elif v > best * (1 + delta):
            cnt += 1
            if cnt >= patience:
                return best_ep + 1, ep + 1
        else:
            cnt = 0
    return None, None

def gap_onset(tr_acc, va_acc, thr=0.10):
    """Criterion B: first epoch with train_acc - val_acc > thr."""
    for ep, (a, b) in enumerate(zip(tr_acc, va_acc)):
        if a - b > thr:
            return ep + 1
    return None

H, summary = {}, {}
for name, (arch, extra, wd) in RUNS.items():
    print(f"\n=== {name} ===")
    set_seed(0)
    m = CNN(**arch, **extra)
    h = train_model(m, xtr, ytr, xva, yva, epochs=EPOCHS, lr=1e-3, bs=128, wd=wd)
    te_loss, te_acc, _ = evaluate(m, xte, yte)
    e_star, trig = overfit_onset(h["val_loss"])
    summary[name] = dict(params=count_params(m), best_val_acc=max(h["val_acc"]),
                         final_val_acc=h["val_acc"][-1], final_train_acc=h["train_acc"][-1],
                         final_gap=h["train_acc"][-1] - h["val_acc"][-1],
                         min_val_loss=min(h["val_loss"]), final_val_loss=h["val_loss"][-1],
                         onset_epoch_valloss=e_star, onset_trigger_epoch=trig,
                         onset_epoch_gap10=gap_onset(h["train_acc"], h["val_acc"]),
                         test_acc_final=te_acc, final_w_norm=h["w_norm"][-1])
    H[name] = h
    print(summary[name])
json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)
json.dump(H, open(f"{args.out}/histories.json", "w"))

ep = np.arange(1, EPOCHS + 1)
# ---- Fig 1: the four requested curves for the large CNN, with onset marked
h = H["large"]; e_star = summary["large"]["onset_epoch_valloss"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ep, h["train_loss"], label="train loss"); ax[0].plot(ep, h["val_loss"], label="val loss")
ax[1].plot(ep, h["train_acc"], label="train acc"); ax[1].plot(ep, h["val_acc"], label="val acc")
for a in ax:
    if e_star: a.axvline(e_star, color="r", ls=":", label=f"overfitting onset (epoch {e_star})")
    a.set_xlabel("epoch"); a.legend()
ax[0].set_title("Large CNN: loss"); ax[1].set_title("Large CNN: accuracy")
plt.tight_layout(); plt.savefig(f"{args.out}/fig1_large_cnn_curves.png", dpi=150); plt.close()

# ---- Fig 2: model size effect (small vs large)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for n, c in [("small", "tab:blue"), ("large", "tab:red")]:
    ax[0].plot(ep, H[n]["val_loss"], c=c, label=f"{n} val"); ax[0].plot(ep, H[n]["train_loss"], c=c, ls="--", label=f"{n} train")
    ax[1].plot(ep, H[n]["val_acc"], c=c, label=f"{n} val"); ax[1].plot(ep, H[n]["train_acc"], c=c, ls="--", label=f"{n} train")
    ax[2].plot(ep, np.array(H[n]["train_acc"]) - np.array(H[n]["val_acc"]), c=c, label=n)
ax[2].axhline(0.10, c="k", ls=":", label="gap threshold 10%")
for a, t in zip(ax, ["Loss", "Accuracy", "Generalisation gap (train acc - val acc)"]):
    a.set_title(t); a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig(f"{args.out}/fig2_model_size.png", dpi=150); plt.close()

# ---- Fig 3: remedies
cols = {"large": "tab:red", "large+dropout": "tab:green", "large+wd": "tab:purple"}
fig, ax = plt.subplots(1, 4, figsize=(19, 4))
for n, c in cols.items():
    ax[0].plot(ep, H[n]["val_loss"], c=c, label=n)
    ax[1].plot(ep, H[n]["val_acc"], c=c, label=n)
    ax[2].plot(ep, np.array(H[n]["train_acc"]) - np.array(H[n]["val_acc"]), c=c, label=n)
    ax[3].plot(ep, H[n]["w_norm"], c=c, label=n)
for a, t in zip(ax, ["Validation loss", "Validation accuracy", "Gap (train - val acc)", "Global weight L2 norm"]):
    a.set_title(t); a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig(f"{args.out}/fig3_remedies.png", dpi=150); plt.close()

# ---- Fig 4: per-method loss curves
fig, ax = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for a, n in zip(ax, cols):
    a.plot(ep, H[n]["train_loss"], label="train"); a.plot(ep, H[n]["val_loss"], label="val")
    a.set_title(n); a.set_xlabel("epoch"); a.legend()
plt.tight_layout(); plt.savefig(f"{args.out}/fig4_remedies_loss.png", dpi=150); plt.close()

print("\nSummary table:")
for n, s in summary.items():
    print(f"{n:15s} params={s['params']:>9,} best_val={s['best_val_acc']:.3f} "
          f"final_gap={s['final_gap']:.3f} onset={s['onset_epoch_valloss']} test={s['test_acc_final']:.3f}")
