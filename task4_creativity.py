"""Task 4 (creativity): a hybrid CNN + MLP network, the "Conv-Mixer".

Idea: use each architecture where its prior fits.
  * A small CNN stem (2 conv blocks) extracts LOCAL features with shared 3x3 filters
    (locality + translation equivariance, the strength of the CNN in Task 1).
  * The resulting 8x8x128 feature map is cut into 64 tokens (one per spatial location,
    each describing a ~10x10-pixel patch). MLP-Mixer blocks then process the tokens with
      - a token-mixing MLP across the 64 positions (every output depends on ALL positions:
        a global receptive field in one layer, which a 3x3 CNN only reaches after many layers),
      - a channel-mixing MLP across the 128 features of each position (like a 1x1 conv).
  * LayerNorm + global average pooling + a linear classifier.
An ablation without the token-mixing MLP (so the MLP part only mixes features per position)
shows how much the global spatial mixing contributes; a run with the augmentation of Task 3
shows how much the hybrid gains when overfitting is reduced.

The models are trained with the protocol of the final run of Task 1 (all 50k training images,
20 epochs, Adam lr 1e-3, batch 64, test set monitored only for the curves) and compared with
the Task 1 MLP and CNN, and (with augmentation) with the Task 3 CNN.

Usage:
    python task4_creativity.py                    # all runs, benchmark, figures
    python task4_creativity.py --runs hybrid      # train only the listed run(s)
    python task4_creativity.py --plot_only        # benchmark + figures from saved runs
    python task4_creativity.py --quick            # tiny debug run (writes to results_task4_quick/)
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from torch.utils.flop_counter import FlopCounterMode
from common import *
from augment import Augment


# ====================================== model ===========================================
class MixerBlock(nn.Module):
    """x (N, T tokens, C channels) -> x + TokenMLP(LN(x)) -> x + ChannelMLP(LN(x))."""
    def __init__(self, tokens, dim, token_hidden, channel_hidden, token_mixing=True):
        super().__init__()
        self.token_mixing = token_mixing
        if token_mixing:
            self.norm1 = nn.LayerNorm(dim)
            self.token_mlp = nn.Sequential(nn.Linear(tokens, token_hidden), nn.GELU(),
                                           nn.Linear(token_hidden, tokens))
        self.norm2 = nn.LayerNorm(dim)
        self.channel_mlp = nn.Sequential(nn.Linear(dim, channel_hidden), nn.GELU(),
                                         nn.Linear(channel_hidden, dim))

    def forward(self, x):
        if self.token_mixing:   # mix information ACROSS positions (same MLP for every channel)
            x = x + self.token_mlp(self.norm1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.channel_mlp(self.norm2(x))   # mix features WITHIN each position


class ConvMixer(nn.Module):
    def __init__(self, stem=(64, 128), depth=4, token_hidden=128, channel_hidden=512,
                 token_mixing=True):
        super().__init__()
        layers, c = [], 3
        for co in stem:
            layers += [nn.Conv2d(c, co, 3, padding=1), nn.BatchNorm2d(co), nn.ReLU(),
                       nn.MaxPool2d(2)]
            c = co
        self.stem = nn.Sequential(*layers)
        side = 32 // 2 ** len(stem)
        self.side, self.tokens = side, side * side
        self.blocks = nn.Sequential(*[MixerBlock(self.tokens, c, token_hidden, channel_hidden,
                                                 token_mixing) for _ in range(depth)])
        self.norm = nn.LayerNorm(c)
        self.head = nn.Linear(c, 10)

    def forward(self, x):
        f = self.stem(x)                          # (N, 128, 8, 8)  local CNN features
        t = f.flatten(2).transpose(1, 2)          # (N, 64, 128)    one token per location
        t = self.norm(self.blocks(t))             # MLP mixing of tokens and channels
        return self.head(t.mean(1))               # global average pool -> 10 classes


RUNS = {
    "hybrid": dict(token_mixing=True, aug=False),
    "hybrid_no_tokmix": dict(token_mixing=False, aug=False),   # ablation
    "hybrid+aug": dict(token_mixing=True, aug=True),           # with the Task 3 augmentation
}
DEFAULT_RUNS = ["hybrid", "hybrid_no_tokmix", "hybrid+aug"]
NAMES = {"MLP": "MLP (Task 1)", "CNN": "CNN (Task 1)", "hybrid": "Conv-Mixer (hybrid)",
         "hybrid_no_tokmix": "Hybrid without token mixing",
         "CNN+aug": "CNN + augmentation (Task 3)", "hybrid+aug": "Conv-Mixer + augmentation"}
COLORS = {"MLP": "#ff7f0e", "CNN": "#1f77b4", "hybrid": "#2ca02c", "hybrid_no_tokmix": "#9467bd"}
LR, BS = 1e-3, 64
CNN_CFG = dict(channels=(64, 128, 256), fc=128, bn=True)
MLP_CFG = dict(hidden=(1024, 512), dropout=0.3)


# ====================================== drawing =========================================
def draw_architecture(path):
    fig, ax = plt.subplots(figsize=(16, 7.2))
    ax.set_xlim(0, 16); ax.set_ylim(0, 7.2); ax.axis("off")
    STY = {"cnn": ("#dbe9f6", "#1f77b4"), "mlp": ("#fde3c8", "#e6700b"), "io": ("#eeeeee", "#666666")}

    def box(x, y, w, h, text, kind, fs=9):
        fc, ec = STY[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    def arrow(x0, y0, x1, y1, label=None, dy=0.18):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1.3, color="#333"))
        if label:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", fontsize=7.5, color="#333")

    # ---- main pipeline
    y, h = 4.6, 1.5
    xs = [0.2, 2.15, 4.35, 6.55, 8.75, 11.25, 13.6]
    ws = [1.45, 1.75, 1.75, 1.75, 2.0, 1.85, 1.9]
    texts = ["Input image",
             "Conv 3x3, 64\nBatchNorm, ReLU\nMaxPool 2x2",
             "Conv 3x3, 128\nBatchNorm, ReLU\nMaxPool 2x2",
             "Reshape to tokens\n(one token per\n8x8 location)",
             "Mixer block\nx 4\n(see below)",
             "LayerNorm\nGlobal average\npool over tokens",
             "Linear 128 -> 10\nsoftmax"]
    kinds = ["io", "cnn", "cnn", "io", "mlp", "io", "mlp"]
    shapes = ["32x32x3", "16x16x64", "8x8x128", "64 tokens x 128", "64 tokens x 128", "128",
              "10 class scores"]
    for x, w, t, k, sh in zip(xs, ws, texts, kinds, shapes):
        box(x, y, w, h, t, k)
        ax.text(x + w / 2, y - 0.25, "out: " + sh, ha="center", fontsize=8, color="#444")
    for i in range(len(xs) - 1):
        arrow(xs[i] + ws[i], y + h / 2, xs[i + 1], y + h / 2)
    ax.text(3.95, 6.45, "CNN part: local feature extractor (shared 3x3 filters)", ha="center",
            fontsize=10, color="#1f77b4", weight="bold")
    ax.text(12.1, 6.45, "MLP part: global mixing of the patch tokens", ha="center",
            fontsize=10, color="#e6700b", weight="bold")
    ax.plot([2.1, 6.15], [6.25, 6.25], c="#1f77b4", lw=2)
    ax.plot([8.7, 15.55], [6.25, 6.25], c="#e6700b", lw=2)

    # ---- mixer block detail
    yb, hb = 1.05, 1.45
    ym = yb + hb / 2
    ax.add_patch(FancyBboxPatch((0.25, 0.35), 15.4, 3.4, boxstyle="round,pad=0.02,rounding_size=0.2",
                                fc="white", ec="#e6700b", lw=1.2, ls="--"))
    ax.text(0.5, 3.45, "Mixer block (input X: 64 tokens x 128 channels)", fontsize=10,
            weight="bold", color="#e6700b")
    bx = [1.25, 3.0, 6.25, 7.55, 9.3, 12.55]
    bw = [1.35, 2.85, 0.6, 1.35, 2.85, 0.6]
    bt = ["LayerNorm",
          "Token-mixing MLP\nalong the 64 positions\n64 -> 128 -> 64, GELU\n(same for every channel)",
          "+", "LayerNorm",
          "Channel-mixing MLP\nalong the 128 features\n128 -> 512 -> 128, GELU\n(same for every position)",
          "+"]
    bk = ["io", "mlp", "io", "io", "mlp", "io"]
    for x, w, t, k in zip(bx, bw, bt, bk):
        box(x, yb, w, hb, t, k, fs=14 if t == "+" else 8.5)
    arrow(0.45, ym, bx[0], ym); ax.text(0.5, ym + 0.12, "X", fontsize=9)
    for i in range(len(bx) - 1):
        arrow(bx[i] + bw[i], ym, bx[i + 1], ym)
    arrow(bx[-1] + bw[-1], ym, 14.3, ym); ax.text(14.4, ym - 0.08, "output\n(64 x 128)", fontsize=8, va="center")
    # skip connections
    for x0, x1 in [(0.85, bx[2] + bw[2] / 2), (7.2, bx[5] + bw[5] / 2)]:
        ax.plot([x0, x0, x1], [ym, yb + hb + 0.45, yb + hb + 0.45], c="#333", lw=1.1)
        ax.annotate("", (x1, yb + hb), (x1, yb + hb + 0.45), arrowprops=dict(arrowstyle="->", lw=1.1))
        ax.text((x0 + x1) / 2, yb + hb + 0.55, "skip connection", ha="center", fontsize=7.5)
    ax.text(bx[1] + bw[1] / 2, 0.62, "global: each output position sees all 64 positions",
            ha="center", fontsize=7.5, style="italic")
    ax.text(bx[4] + bw[4] / 2, 0.62, "local: acts like a 1x1 convolution",
            ha="center", fontsize=7.5, style="italic")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


# ====================================== helpers =========================================
def flops_per_image(model, dev):
    model.eval()
    with FlopCounterMode(display=False) as fc:
        model(torch.zeros(1, 3, 32, 32, device=dev))
    return fc.get_total_flops()


def benchmark(model, bs, dev, steps=40, warmup=5, repeats=3):
    """Training-step throughput on the current device -> estimated seconds per epoch (50k).
    The fastest of `repeats` timings is used (least disturbed by other processes)."""
    model.to(dev).train()
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    x = torch.randn(bs, 3, 32, 32, device=dev); y = torch.randint(0, 10, (bs,), device=dev)
    times = []
    for _ in range(repeats):
        for i in range(warmup + steps):
            if i == warmup:
                if dev.type == "cuda": torch.cuda.synchronize()
                t0 = time.time()
            opt.zero_grad(); F.cross_entropy(model(x), y).backward(); opt.step()
        if dev.type == "cuda": torch.cuda.synchronize()
        times.append((time.time() - t0) / steps * 50000 / bs)
    return min(times)


def token_mixing_matrices(model):
    """Effective linear token-mixing matrix W2 @ W1 (64 x 64) of every block (GELU ignored)."""
    out = []
    for b in model.blocks:
        W1 = b.token_mlp[0].weight.detach().cpu(); W2 = b.token_mlp[2].weight.detach().cpu()
        out.append((W1, W2 @ W1))
    return out


# ====================================== main ============================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--plot_only", action="store_true")
    ap.add_argument("--ckpt_dir", default=None, help="save a checkpoint every epoch (resumable)")
    ap.add_argument("--no_analysis", action="store_true", help="only train, no figures")
    ap.add_argument("--task1", default="results_task1")
    ap.add_argument("--task3", default="results_task3")
    ap.add_argument("--out", default="results_task4")
    args = ap.parse_args()
    if args.quick and args.out == "results_task4":
        args.out = "results_task4_quick"          # a debug run never overwrites the real results
    os.makedirs(args.out, exist_ok=True)
    EPOCHS = 2 if args.quick else args.epochs
    set_seed(0)
    dev = get_device(); print("device:", dev)
    draw_architecture(f"{args.out}/fig1_architecture.png")
    xtr, ytr, xte, yte = load_cifar(dev, quick=args.quick)

    def build(name):
        return ConvMixer(token_mixing=RUNS[name]["token_mixing"])

    if not args.plot_only:
        for name in (args.runs if args.runs is not None else DEFAULT_RUNS):
            print(f"\n=== {name} ===", flush=True)
            set_seed(0)
            m = build(name)
            print(f"params: {count_params(m):,}")
            if dev.type == "cpu":          # faster convolutions on CPU, same results
                m = m.to(memory_format=torch.channels_last)
            ckpt = None
            if args.ckpt_dir:
                os.makedirs(args.ckpt_dir, exist_ok=True); ckpt = f"{args.ckpt_dir}/task4_{name}.ckpt"
            h = train_model(m, xtr, ytr, xte, yte, epochs=EPOCHS, lr=LR, bs=BS,
                            augment=Augment() if RUNS[name]["aug"] else None, ckpt=ckpt)
            torch.save(m.state_dict(), f"{args.out}/{name}.pt")
            json.dump(h, open(f"{args.out}/history_{name}.json", "w"))
    if args.no_analysis:
        raise SystemExit

    # ---------------- collect all models (Task 1, Task 3 and the hybrids) ----------------
    models, hists = {}, {}
    t1h = json.load(open(f"{args.task1}/histories.json"))
    for n, mk in [("MLP", lambda: MLP(**MLP_CFG)), ("CNN", lambda: CNN(**CNN_CFG))]:
        m = mk(); m.load_state_dict(torch.load(f"{args.task1}/{n}.pt", map_location=dev))
        models[n], hists[n] = m.to(dev).eval(), t1h[n]
    if os.path.exists(f"{args.task3}/CNN_aug.pt"):
        m = CNN(**CNN_CFG); m.load_state_dict(torch.load(f"{args.task3}/CNN_aug.pt", map_location=dev))
        models["CNN+aug"] = m.to(dev).eval()
        hists["CNN+aug"] = json.load(open(f"{args.task3}/history_aug.json"))
    for n in RUNS:
        if os.path.exists(f"{args.out}/{n}.pt"):
            m = build(n); m.load_state_dict(torch.load(f"{args.out}/{n}.pt", map_location=dev))
            models[n], hists[n] = m.to(dev).eval(), json.load(open(f"{args.out}/history_{n}.json"))

    summary = {}
    for n, m in models.items():
        loss, acc, _ = evaluate(m, xte, yte)
        h = hists[n]
        summary[n] = dict(test_acc=acc, test_loss=loss, params=count_params(m),
                          weights_mb=model_size_mb(m),
                          mflops_per_image=flops_per_image(m, dev) / 1e6,
                          final_train_acc=h["train_acc"][-1],
                          final_gap=h["train_acc"][-1] - h["val_acc"][-1],
                          best_test_acc_curve=max(h["val_acc"]))
    # speed on the SAME device for all architectures (Task 1 times were measured on a T4)
    for n, mk, bs in [("MLP", lambda: MLP(**MLP_CFG), 128), ("CNN", lambda: CNN(**CNN_CFG), 64),
                      ("hybrid", lambda: build("hybrid"), BS),
                      ("hybrid_no_tokmix", lambda: build("hybrid_no_tokmix"), BS)]:
        set_seed(0)
        s = benchmark(mk(), bs, dev)
        summary.setdefault(n, {})["bench_sec_per_epoch"] = s
        summary[n]["bench_device"] = str(dev)
        print(f"benchmark {n}: {s:.1f} s/epoch on {dev}")
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=2)
    for n, s in summary.items():
        if "test_acc" in s:
            print(f"{n:17s} test {s['test_acc']:.4f} | params {s['params']:>9,} | "
                  f"{s['mflops_per_image']:.1f} MFLOPs | train {s['final_train_acc']:.3f} | "
                  f"gap {s['final_gap']:.3f}")

    # ---------------- Fig 2: learning curves ----------------
    base = [n for n in ("MLP", "CNN", "hybrid", "hybrid_no_tokmix") if n in hists]
    aug_runs = [(n, b) for n, b in [("CNN+aug", "CNN"), ("hybrid+aug", "hybrid")] if n in hists]
    n_pan = 3 if len(aug_runs) == 2 else 2
    fig, ax = plt.subplots(1, n_pan, figsize=(6 * n_pan - 1, 4.3))
    for n in base:
        h, c = hists[n], COLORS[n]; ep = np.arange(1, len(h["val_acc"]) + 1)
        ax[0].plot(ep, h["val_acc"], c=c, lw=2, label=f"{NAMES[n]}: test")
        ax[0].plot(ep, h["train_acc"], c=c, lw=1.3, ls="--", label=f"{NAMES[n]}: train")
        ax[1].plot(ep, h["val_loss"], c=c, lw=2, label=NAMES[n])
    for n, base_n in (aug_runs if n_pan == 3 else []):
        if n in hists:
            h, c = hists[n], COLORS[base_n]; ep = np.arange(1, len(h["val_acc"]) + 1)
            ax[2].plot(ep, h["val_acc"], c=c, lw=2, label=f"{NAMES[n]}: test")
            ax[2].plot(ep, h["train_acc"], c=c, lw=1.3, ls="--", label=f"{NAMES[n]}: train")
    for a, t in zip(ax, ["Accuracy, no augmentation", "Test loss, no augmentation",
                         "Accuracy, with augmentation (Task 3 pipeline)"]):
        a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=0.25); a.legend(fontsize=7)
        a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    plt.tight_layout(); plt.savefig(f"{args.out}/fig2_learning_curves.png", dpi=150); plt.close()

    # ---------------- Fig 3: comparison bars ----------------
    cmp = [n for n in ("MLP", "CNN", "hybrid", "hybrid_no_tokmix") if n in summary and "test_acc" in summary[n]]
    labels = ["MLP", "CNN", "Conv-Mixer", "Conv-Mixer\nno token mix"][:len(cmp)]
    labels = [{"MLP": "MLP", "CNN": "CNN", "hybrid": "Conv-Mixer",
               "hybrid_no_tokmix": "Hybrid, no\ntoken mixing"}[n] for n in cmp]
    panels = [("test_acc", "Test accuracy (%)", 100), ("params", "Parameters (millions)", 1e-6),
              ("mflops_per_image", "MFLOPs per image (forward)", 1),
              ("bench_sec_per_epoch", f"Training time per epoch, s ({dev.type.upper()})", 1)]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    for a, (k, t, sc) in zip(ax, panels):
        v = [summary[n][k] * sc for n in cmp]
        a.bar(labels, v, color=[COLORS[n] for n in cmp], width=0.6)
        for i, vi in enumerate(v):
            a.text(i, vi, f"{vi:.1f}" if vi >= 1 else f"{vi:.2f}", ha="center", va="bottom", fontsize=8)
        a.set_title(t, fontsize=10); a.grid(axis="y", alpha=0.25); a.tick_params(axis="x", labelsize=8)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig3_comparison.png", dpi=150); plt.close()

    # ---------------- Fig 4: what does the token-mixing MLP learn? ----------------
    if "hybrid" in models:
        mats = token_mixing_matrices(models["hybrid"])
        S = models["hybrid"].side
        yy, xx = np.meshgrid(np.arange(S), np.arange(S), indexing="ij")
        pos = np.stack([yy.ravel(), xx.ravel()], 1)
        dist = np.sqrt(((pos[:, None] - pos[None]) ** 2).sum(-1))
        fig = plt.figure(figsize=(16, 7.2))
        gs = fig.add_gridspec(3, 9, height_ratios=[1, 1, 1.25], hspace=0.55, wspace=0.25)
        W1 = mats[0][0]
        # row 1: first-layer token-mixing weights of 8 hidden units (block 1), one 8x8 map each
        order = W1.norm(dim=1).argsort(descending=True)[:8]
        for j, u in enumerate(order):
            a = fig.add_subplot(gs[0, j]); w = W1[u].view(S, S).numpy(); lim = np.abs(w).max()
            a.imshow(w, cmap="RdBu_r", vmin=-lim, vmax=lim); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"unit {int(u)}", fontsize=8)
            if j == 0:
                a.set_ylabel("block 1: token-mixing\nweights of one hidden\nunit (8x8 positions)",
                             fontsize=8)
        # row 2: effective mixing map (which input positions feed one output position)
        queries = [(0, 0), (3, 3), (7, 4)]
        col = 0
        for b in [0, len(mats) - 1]:
            M = mats[b][1].numpy()
            for (qy, qx) in queries:
                if col >= 8: break
                a = fig.add_subplot(gs[1, col]); col += 1
                mrow = M[qy * S + qx].reshape(S, S); lim = np.abs(mrow).max()
                a.imshow(mrow, cmap="RdBu_r", vmin=-lim, vmax=lim)
                a.scatter([qx], [qy], marker="x", c="k", s=30)
                a.set_xticks([]); a.set_yticks([])
                a.set_title(f"block {b + 1}, output ({qy},{qx})", fontsize=7.5)
                if col == 1:
                    a.set_ylabel("effective mixing W2 W1:\nweight of each input\nposition for output x",
                                 fontsize=8)
        # row 3: locality profile = mean |mixing weight| as a function of distance
        a = fig.add_subplot(gs[2, 1:6])
        dbin = np.round(dist).astype(int)
        ds = [d for d in np.unique(dbin) if (dbin == d).sum() >= 30]   # skip the rare corner-to-corner bins
        shades = plt.cm.Greens(np.linspace(0.45, 0.95, len(mats)))   # ordered blocks: one hue
        for b, (_, M) in enumerate(mats):
            A = np.abs(M.numpy()); prof = [A[dbin == d].mean() for d in ds]
            a.plot(ds, np.array(prof) / np.mean(A), marker="o", ms=4, lw=1.8, c=shades[b],
                   label=f"block {b + 1}")
        a.axhline(1, c="k", ls=":", lw=1)
        a.set_xlabel("distance between input and output position (rounded, in 8x8 grid units; 1 unit = 4 pixels)")
        a.set_ylabel("mean |weight| / overall mean"); a.grid(alpha=0.25); a.legend(fontsize=8)
        a.set_title("Locality of the learned token mixing (1 = no preference for nearby positions)",
                    fontsize=9.5)
        plt.savefig(f"{args.out}/fig4_token_mixing.png", dpi=150, bbox_inches="tight"); plt.close()
