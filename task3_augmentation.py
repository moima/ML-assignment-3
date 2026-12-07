"""Task 3: data augmentation.
Shows what each transformation (random crop, rotation, zoom/resize, horizontal and vertical
flip) does to the images, retrains the Task 1 CNN with augmented data and compares it with
the same CNN trained without augmentation (test accuracy, learning curves, confusion
matrices, per-class accuracy, robustness to transformed test images).

The no-augmentation baseline is the final CNN of Task 1 (same architecture, hyperparameters,
number of epochs and training data). By default its saved weights and learning curves are
loaded from results_task1/; use --retrain_baseline to train it again here.

Usage:
    python task3_augmentation.py                     # demo figures, all runs, analysis
    python task3_augmentation.py --runs aug          # train only the listed run(s)
    python task3_augmentation.py --plot_only         # analysis + figures from saved runs
    python task3_augmentation.py --retrain_baseline  # also retrain the baseline CNN
    python task3_augmentation.py --quick             # tiny debug run (writes to results_task3_quick/)
"""
import argparse, json, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from common import *
from augment import Augment, warp

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
ap.add_argument("--epochs", type=int, default=20)
ap.add_argument("--runs", nargs="*", default=None, help="subset of RUNS to train")
ap.add_argument("--plot_only", action="store_true")
ap.add_argument("--ckpt_dir", default=None, help="save a checkpoint every epoch (resumable)")
ap.add_argument("--no_analysis", action="store_true", help="only train, no analysis/figures")
ap.add_argument("--retrain_baseline", action="store_true")
ap.add_argument("--task1", default="results_task1")
ap.add_argument("--out", default="results_task3")
args = ap.parse_args()
if args.quick and args.out == "results_task3":
    args.out = "results_task3_quick"          # a debug run never overwrites the real results
os.makedirs(args.out, exist_ok=True)
EPOCHS = 2 if args.quick else args.epochs
set_seed(0)
dev = get_device(); print("device:", dev)
xtr, ytr, xte, yte = load_cifar(dev, quick=args.quick)

# best CNN configuration of Task 1 (results_task1/summary.json)
CNN_CFG = dict(channels=(64, 128, 256), fc=128, bn=True)
LR, BS = 1e-3, 64
STD_OPS = ("crop", "rotate", "zoom", "hflip")
RUNS = {                                   # name -> augmentation ops used in training
    "aug": STD_OPS,                        # the four label-preserving transformations
    "aug+vflip": STD_OPS + ("vflip",),     # all five transformations of the assignment
}
NAMES = {"none": "No augmentation", "aug": "Augmentation",
         "aug+vflip": "Augmentation + vertical flip"}
COLORS = {"none": "#1f77b4", "aug": "#2ca02c", "aug+vflip": "#9467bd"}


def show(ax, img, title=None):
    """Display one normalized (3,32,32) image."""
    img = (img.cpu() * STD[0] + MEAN[0]).clamp(0, 1).permute(1, 2, 0)
    ax.imshow(img, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


# =============================== 1. what each transformation does ======================
def demo_figures():
    torch.manual_seed(1)
    cls_show = [0, 1, 2, 3, 7, 8]               # airplane, automobile, bird, cat, horse, ship
    idx = [int((ytr == c).nonzero()[0]) for c in cls_show]
    x = xtr[idx]
    a = Augment()                               # default ranges used for training
    n = len(idx)
    rows = []                                   # (row title, images, per-image labels)
    rows.append(("Original", x, [CLASSES[c] for c in cls_show]))
    p = a.sample(n, x.device); t = {"tx": p["tx"], "ty": p["ty"]}
    rows.append(("Random crop\n(pad 4, crop 32)", warp(x, **t),
                 [f"dx={int(u):+d}, dy={int(v):+d}" for u, v in zip(p["tx"], p["ty"])]))
    ang = torch.linspace(-15, 15, n, device=x.device)[torch.randperm(n)]
    rows.append(("Rotation\n(+-15 deg)", warp(x, angle=ang), [f"{float(v):+.0f} deg" for v in ang]))
    sc = torch.linspace(0.9, 1.2, n, device=x.device)[torch.randperm(n)]
    rows.append(("Zoom / resize\n(x0.9 - x1.2)", warp(x, scale=sc), [f"x{float(v):.2f}" for v in sc]))
    rows.append(("Horizontal flip", warp(x, fx=-1.0), [""] * n))
    rows.append(("Vertical flip", warp(x, fy=-1.0), [""] * n))
    torch.manual_seed(3)
    rows.append(("Combined, random\n(crop + rotation\n+ zoom + h-flip)", Augment(STD_OPS)(x), [""] * n))

    fig, axs = plt.subplots(len(rows), n, figsize=(1.55 * n + 1.6, 1.62 * len(rows)))
    for r, (name, imgs, labels) in enumerate(rows):
        for c in range(n):
            show(axs[r, c], imgs[c], labels[c] or None)
        axs[r, 0].set_ylabel(name, fontsize=9, rotation=0, ha="right", va="center", labelpad=8)
    fig.suptitle("Effect of each augmentation on CIFAR-10 training images "
                 "(grey = pixels from outside the image, filled with the mean colour)", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig1_transformations.png", dpi=150); plt.close()

    # one image -> many additional training images
    torch.manual_seed(5)
    k = 9
    fig, axs = plt.subplots(2, k + 1, figsize=(1.45 * (k + 1), 3.7))
    for r, c in enumerate([3, 7]):              # a cat and a horse
        i = int((ytr == c).nonzero()[1])
        x1 = xtr[i:i + 1].repeat(k, 1, 1, 1)
        show(axs[r, 0], xtr[i], f"original ({CLASSES[c]})")
        for j, im in enumerate(Augment()(x1)):
            show(axs[r, j + 1], im, f"copy {j + 1}")
    fig.suptitle("Additional images generated from one training image by random "
                 "crop + rotation + zoom + horizontal flip", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig2_augmented_copies.png", dpi=150); plt.close()


# =============================== 2. training ============================================
def train_run(name, ops):
    print(f"\n=== {name}: {Augment(ops) if ops else 'no augmentation'} ===", flush=True)
    set_seed(0)
    m = CNN(**CNN_CFG)
    if dev.type == "cpu":                  # faster convolutions on CPU, same results
        m = m.to(memory_format=torch.channels_last)
    ckpt = None
    if args.ckpt_dir:
        os.makedirs(args.ckpt_dir, exist_ok=True); ckpt = f"{args.ckpt_dir}/task3_{name}.ckpt"
    # as in the final run of Task 1: all 50k training images, test set monitored each epoch
    # (only for the learning curves; nothing is selected with it)
    h = train_model(m, xtr, ytr, xte, yte, epochs=EPOCHS, lr=LR, bs=BS,
                    augment=Augment(ops) if ops else None, ckpt=ckpt)
    h["ops"] = list(ops)
    torch.save(m.state_dict(), f"{args.out}/CNN_{name}.pt")
    json.dump(h, open(f"{args.out}/history_{name}.json", "w"))


if not args.no_analysis:
    demo_figures()
if not args.plot_only:
    if args.retrain_baseline:
        train_run("none", ())
    for name in (args.runs if args.runs is not None else RUNS):
        train_run(name, RUNS[name])
if args.no_analysis:
    raise SystemExit


# =============================== 3. analysis ============================================
def load_models():
    models, hists = {}, {}
    for name in ["none"] + list(RUNS):
        own = f"{args.out}/CNN_{name}.pt"
        if os.path.exists(own):
            w, h = own, json.load(open(f"{args.out}/history_{name}.json"))
        elif name == "none" and os.path.exists(f"{args.task1}/CNN.pt"):
            w, h = f"{args.task1}/CNN.pt", json.load(open(f"{args.task1}/histories.json"))["CNN"]
        else:
            continue
        m = CNN(**CNN_CFG).to(dev)
        m.load_state_dict(torch.load(w, map_location=dev)); m.eval()
        models[name], hists[name] = m, h
        print(f"loaded {name} from {w}")
    return models, hists


models, hists = load_models()
if not models:
    raise SystemExit("no trained models found")

# test-time transformations: how much does each transformation change the network's output?
TEST_TF = {
    "Original": {},
    "Shift (4, 4) px": dict(tx=4.0, ty=4.0),
    "Rotate 15 deg": dict(angle=15.0),
    "Zoom x1.2": dict(scale=1.2),
    "Zoom x0.9": dict(scale=0.9),
    "Horizontal flip": dict(fx=-1.0),
    "Vertical flip": dict(fy=-1.0),
}

summary, preds = {}, {}
for name, m in models.items():
    loss, acc, p = evaluate(m, xte, yte)
    p = p.cpu().numpy(); preds[name] = p
    y = yte.cpu().numpy()
    cm = confusion_matrix(y, p, labels=range(10))
    rob, cons = {}, {}
    for tname, kw in TEST_TF.items():
        _, a_t, p_t = evaluate(m, warp(xte, **kw) if kw else xte, yte)
        rob[tname] = a_t
        cons[tname] = float((p_t.cpu().numpy() == p).mean())   # prediction unchanged
    h = hists[name]
    summary[name] = dict(
        train_ops=h.get("ops", []), test_acc=acc, test_loss=loss,
        final_train_acc_clean=h["train_acc"][-1],
        final_gap=h["train_acc"][-1] - h["val_acc"][-1],
        min_test_loss=min(h["val_loss"]), final_test_loss=h["val_loss"][-1],
        per_class_acc={c: float(cm[i, i] / cm[i].sum()) for i, c in enumerate(CLASSES)},
        robustness_acc=rob, prediction_consistency=cons,
        sec_per_epoch=float(np.mean(h["epoch_time"])),
        confusion_matrix=cm.tolist())
    print(f"{name:10s} test acc {acc:.4f} | train(clean) {h['train_acc'][-1]:.3f} | "
          f"gap {summary[name]['final_gap']:.3f} | test loss {loss:.3f}")
json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)

names = list(models)
# ---- Fig 3: learning curves
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
for n in names:
    h, c = hists[n], COLORS[n]
    ep = np.arange(1, len(h["val_acc"]) + 1)
    ax[0].plot(ep, h["val_acc"], c=c, lw=2, label=f"{NAMES[n]}: test")
    ax[0].plot(ep, h["train_acc"], c=c, lw=1.5, ls="--", label=f"{NAMES[n]}: train")
    ax[1].plot(ep, h["val_loss"], c=c, lw=2, label=f"{NAMES[n]}: test")
    ax[1].plot(ep, h["train_loss"], c=c, lw=1.5, ls="--", label=f"{NAMES[n]}: train")
    ax[2].plot(ep, np.array(h["train_acc"]) - np.array(h["val_acc"]), c=c, lw=2, label=NAMES[n])
for a, t in zip(ax, ["Accuracy", "Loss", "Generalization gap (train - test accuracy)"]):
    a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=0.25); a.legend(fontsize=7)
    a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
plt.tight_layout(); plt.savefig(f"{args.out}/fig3_learning_curves.png", dpi=150); plt.close()

# ---- Fig 4: confusion matrices (row-normalized, %) and their difference
main = "aug" if "aug" in models else names[-1]
pair = [n for n in ("none", main) if n in models]
fig, ax = plt.subplots(1, len(pair) + 1, figsize=(6.2 * (len(pair) + 1), 5.6))
cms = {}
for a, n in zip(ax, pair):
    cm = np.array(summary[n]["confusion_matrix"], float)
    cms[n] = 100 * cm / cm.sum(1, keepdims=True)
    a.imshow(cms[n], cmap="Blues", vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            v = cms[n][i, j]
            a.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                   color="white" if v > 55 else "black")
    a.set_title(f"{NAMES[n]} (test acc {100 * summary[n]['test_acc']:.1f}%)")
if len(pair) == 2:
    d = cms[pair[1]] - cms[pair[0]]
    lim = max(5, np.abs(d).max())
    im = ax[-1].imshow(d, cmap="RdBu", vmin=-lim, vmax=lim)
    for i in range(10):
        for j in range(10):
            ax[-1].text(j, i, f"{d[i, j]:+.0f}", ha="center", va="center", fontsize=7)
    ax[-1].set_title("Difference (augmentation - no augmentation), % points")
    plt.colorbar(im, ax=ax[-1], fraction=0.046)
for a in ax:
    a.set_xticks(range(10)); a.set_xticklabels(CLASSES, rotation=60, fontsize=8)
    a.set_yticks(range(10)); a.set_yticklabels(CLASSES, fontsize=8)
    a.set_xlabel("predicted class"); a.set_ylabel("true class")
plt.tight_layout(); plt.savefig(f"{args.out}/fig4_confusion_matrices.png", dpi=150); plt.close()

# ---- Fig 5: per-class accuracy
fig, ax = plt.subplots(figsize=(12, 4.4))
w = 0.8 / len(names)
for k, n in enumerate(names):
    v = [100 * summary[n]["per_class_acc"][c] for c in CLASSES]
    ax.bar(np.arange(10) + (k - (len(names) - 1) / 2) * w, v, w * 0.92, color=COLORS[n], label=NAMES[n])
ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES)
ax.set_ylabel("test accuracy (%)"); ax.set_ylim(40, 100); ax.grid(axis="y", alpha=0.25)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
ax.set_title("Per-class test accuracy")
plt.tight_layout(); plt.savefig(f"{args.out}/fig5_per_class_accuracy.png", dpi=150); plt.close()

# ---- Fig 6: robustness to transformed test images
fig, ax = plt.subplots(figsize=(12, 4.4))
tn = list(TEST_TF)
for k, n in enumerate(names):
    v = [100 * summary[n]["robustness_acc"][t] for t in tn]
    x = np.arange(len(tn)) + (k - (len(names) - 1) / 2) * w
    ax.bar(x, v, w * 0.92, color=COLORS[n], label=NAMES[n])
    for xi, vi in zip(x, v):
        ax.text(xi, vi + 0.8, f"{vi:.0f}", ha="center", fontsize=7)
ax.set_xticks(range(len(tn))); ax.set_xticklabels(tn)
ax.set_ylabel("test accuracy (%)"); ax.set_ylim(0, 100); ax.grid(axis="y", alpha=0.25)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, frameon=False)
ax.set_title("Accuracy on transformed test images")
plt.tight_layout(); plt.savefig(f"{args.out}/fig6_robustness.png", dpi=150); plt.close()

print("\nRobustness (test accuracy on transformed test images):")
for n in names:
    print(f"{n:10s} " + "  ".join(f"{t}: {100 * summary[n]['robustness_acc'][t]:.1f}" for t in tn))
