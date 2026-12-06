"""Task 1: CNN vs MLP on CIFAR-10 -- hyperparameter search, 5-fold CV, test eval,
efficiency comparison, weight visualisation.
Usage:  python task1_cnn_vs_mlp.py            (full run)
        python task1_cnn_vs_mlp.py --quick    (tiny debug run)
"""
import argparse, itertools, json, os, time
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--out", default="results_task1")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
set_seed(0)
dev = get_device(); print("device:", dev)
xtr, ytr, xte, yte = load_cifar(dev, quick=args.quick)

SEARCH_EP, CV_EP, FINAL_EP = (2, 2, 3) if args.quick else (10, 15, 20)

# ---------------- hyper-parameter grids (appendix table) ----------------
GRIDS = {
    "MLP": dict(hidden=[(512, 256), (1024, 512), (1024, 512, 256)],
                lr=[1e-3, 3e-4], bs=[64, 128], dropout=[0.0, 0.3]),
    "CNN": dict(channels=[(16, 32, 64), (32, 64, 128), (64, 128, 256)],
                fc=[128, 256], lr=[1e-3, 3e-4], bs=[64, 128]),
}
def build(name, cfg):
    if name == "MLP":
        return MLP(cfg["hidden"], cfg["dropout"])
    return CNN(cfg["channels"], cfg["fc"], bn=True)

# fixed 45k/5k split used only for the hyper-parameter search
g = torch.Generator().manual_seed(0)
perm = torch.randperm(len(xtr), generator=g).to(dev)
n_val = len(xtr) // 10
va_idx, tr_idx = perm[:n_val], perm[n_val:]

best, search_rows = {}, []
for name, grid in GRIDS.items():
    keys = list(grid)
    best_acc = -1
    for vals in itertools.product(*[grid[k] for k in keys]):
        cfg = dict(zip(keys, vals))
        set_seed(0)
        m = build(name, cfg)
        h = train_model(m, xtr[tr_idx], ytr[tr_idx], xtr[va_idx], ytr[va_idx],
                        epochs=SEARCH_EP, lr=cfg["lr"], bs=cfg["bs"], verbose=False)
        acc = max(h["val_acc"])
        search_rows.append(dict(model=name, **{k: str(v) for k, v in cfg.items()},
                                params=count_params(m), val_acc=acc,
                                sec_per_epoch=np.mean(h["epoch_time"])))
        print(f"[search] {name} {cfg} -> val_acc {acc:.4f}", flush=True)
        if acc > best_acc:
            best_acc, best[name] = acc, cfg
pd.DataFrame(search_rows).to_csv(f"{args.out}/hyperparam_search.csv", index=False)
print("best configs:", best)

# ---------------- 5-fold cross-validation with the best config ----------------
results, trained = {}, {}
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
y_np = ytr.cpu().numpy()
for name, cfg in best.items():
    accs, times = [], []
    for f, (a, b) in enumerate(skf.split(np.zeros(len(y_np)), y_np)):
        a, b = torch.tensor(a, device=dev), torch.tensor(b, device=dev)
        set_seed(f)
        m = build(name, cfg)
        h = train_model(m, xtr[a], ytr[a], xtr[b], ytr[b], epochs=CV_EP,
                        lr=cfg["lr"], bs=cfg["bs"], verbose=False)
        accs.append(h["val_acc"][-1]); times.append(np.mean(h["epoch_time"]))
        print(f"[cv] {name} fold {f}: {accs[-1]:.4f}", flush=True)

    # final model on the full 50k training set -> test set
    set_seed(0)
    m = build(name, cfg)
    t0 = time.time()
    h = train_model(m, xtr, ytr, xte, yte, epochs=FINAL_EP, lr=cfg["lr"],
                    bs=cfg["bs"], verbose=True)
    total_t = time.time() - t0
    tl, ta, _ = evaluate(m, xte, yte)
    results[name] = dict(cfg={k: str(v) for k, v in cfg.items()},
                         cv_mean=float(np.mean(accs)), cv_std=float(np.std(accs)),
                         test_acc=ta, params=count_params(m),
                         model_mb=model_size_mb(m),
                         adam_train_state_mb=3 * model_size_mb(m),  # weights+m+v
                         peak_gpu_mb=h["peak_gpu_mb"],
                         sec_per_epoch=float(np.mean(h["epoch_time"])),
                         total_train_sec=total_t, history=h)
    trained[name] = m
    torch.save(m.state_dict(), f"{args.out}/{name}.pt")

json.dump({k: {kk: vv for kk, vv in v.items() if kk != "history"}
           for k, v in results.items()}, open(f"{args.out}/summary.json", "w"), indent=2)
json.dump({k: v["history"] for k, v in results.items()},
          open(f"{args.out}/histories.json", "w"))

# ---------------- figures ----------------
# (a) learning curves
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for n, r in results.items():
    ax[0].plot(r["history"]["val_acc"], label=f"{n} val"); 
    ax[0].plot(r["history"]["train_acc"], "--", label=f"{n} train")
    ax[1].plot(r["history"]["val_loss"], label=f"{n} val")
    ax[1].plot(r["history"]["train_loss"], "--", label=f"{n} train")
ax[0].set(title="Accuracy", xlabel="epoch"); ax[1].set(title="Loss", xlabel="epoch")
ax[0].legend(); ax[1].legend(); plt.tight_layout()
plt.savefig(f"{args.out}/fig_learning_curves.png", dpi=150); plt.close()

# (b) efficiency bar charts
fig, ax = plt.subplots(1, 4, figsize=(15, 3.5))
for a, (key, t) in zip(ax, [("test_acc", "Test accuracy"), ("params", "# parameters"),
                            ("sec_per_epoch", "Sec / epoch"), ("model_mb", "Weights size (MB)")]):
    a.bar(list(results), [results[n][key] for n in results], color=["tab:orange", "tab:blue"])
    a.set_title(t)
plt.tight_layout(); plt.savefig(f"{args.out}/fig_comparison.png", dpi=150); plt.close()

# (c) weight visualisation
def norm01(w):
    return (w - w.min()) / (w.max() - w.min() + 1e-8)

mlp_w = trained["MLP"].net[1].weight.detach().cpu()      # (H, 3072)
n_show = 64
fig, axs = plt.subplots(8, 8, figsize=(8, 8))
for i, a in enumerate(axs.ravel()):
    a.imshow(norm01(mlp_w[i].view(3, 32, 32)).permute(1, 2, 0)); a.axis("off")
plt.suptitle("MLP: first-layer weights (64 of the hidden units), each reshaped to 32x32x3")
plt.savefig(f"{args.out}/fig_mlp_weights.png", dpi=150); plt.close()

cnn_w = trained["CNN"].features[0].weight.detach().cpu()  # (C, 3, 3, 3)
C = cnn_w.shape[0]; cols = 8; rows = int(np.ceil(C / cols))
fig, axs = plt.subplots(rows, cols, figsize=(8, rows))
for i, a in enumerate(np.array(axs).ravel()):
    a.axis("off")
    if i < C:
        a.imshow(norm01(cnn_w[i]).permute(1, 2, 0), interpolation="nearest")
plt.suptitle("CNN: first-layer 3x3 conv filters")
plt.savefig(f"{args.out}/fig_cnn_filters.png", dpi=150); plt.close()

# (d) MLP output-layer class templates (hidden->class weights back-projected to pixels
#     through the first layer; a crude linear 'template' per class)
Ws = [m.weight.detach().cpu() for m in trained["MLP"].net if isinstance(m, torch.nn.Linear)]
T = Ws[-1]
for W in reversed(Ws[:-1]):
    T = T @ W
fig, axs = plt.subplots(2, 5, figsize=(10, 4.5))
for i, a in enumerate(axs.ravel()):
    a.imshow(norm01(T[i].view(3, 32, 32)).permute(1, 2, 0)); a.set_title(CLASSES[i]); a.axis("off")
plt.suptitle("MLP: linear back-projection of each class output to pixel space")
plt.savefig(f"{args.out}/fig_mlp_class_templates.png", dpi=150); plt.close()

print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "history"}
                  for k, v in results.items()}, indent=2))
