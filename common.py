"""Shared utilities: data, models, training loop. Used by task1 and task2."""
import os, time, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def set_seed(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_cifar(device, root="./data", quick=False):
    """Returns normalized tensors (N,3,32,32) on `device`: xtr, ytr, xte, yte."""
    out = []
    for train in (True, False):
        ds = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
        x = torch.tensor(ds.data).permute(0, 3, 1, 2).float() / 255.0
        x = (x - MEAN) / STD
        y = torch.tensor(ds.targets).long()
        out += [x, y]
    xtr, ytr, xte, yte = out
    if quick:  # tiny subset for debugging
        xtr, ytr, xte, yte = xtr[:5000], ytr[:5000], xte[:1000], yte[:1000]
    return xtr.to(device), ytr.to(device), xte.to(device), yte.to(device)


# ---------------------------------------------------------------- models
class MLP(nn.Module):
    """Flatten -> [Linear-ReLU(-Dropout)] x len(hidden) -> Linear(10)."""
    def __init__(self, hidden=(512, 256), dropout=0.0):
        super().__init__()
        layers, d = [nn.Flatten()], 3 * 32 * 32
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    """len(channels) conv blocks (each: `convs_per_block` x [3x3 conv(-BN)-ReLU] + 2x2 maxpool),
    then FC(fc) and FC(10).  Depth = len(channels)*convs_per_block + 2  (>= 4)."""
    def __init__(self, channels=(32, 64, 128), fc=256, convs_per_block=1,
                 dropout=0.0, bn=True, kernel=3):
        super().__init__()
        layers, c_in = [], 3
        for c in channels:
            for _ in range(convs_per_block):
                layers.append(nn.Conv2d(c_in, c, kernel, padding=kernel // 2))
                if bn:
                    layers.append(nn.BatchNorm2d(c))
                layers.append(nn.ReLU())
                c_in = c
            layers.append(nn.MaxPool2d(2))
            if dropout > 0:
                layers.append(nn.Dropout(dropout / 2))
        self.features = nn.Sequential(*layers)
        side = 32 // (2 ** len(channels))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(c_in * side * side, fc), nn.ReLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(fc, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model):
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


# ---------------------------------------------------------------- train / eval
@torch.no_grad()
def evaluate(model, x, y, bs=1000):
    model.eval()
    loss, correct, preds = 0.0, 0, []
    for i in range(0, len(x), bs):
        out = model(x[i:i + bs])
        loss += F.cross_entropy(out, y[i:i + bs], reduction="sum").item()
        p = out.argmax(1)
        correct += (p == y[i:i + bs]).sum().item()
        preds.append(p)
    return loss / len(x), correct / len(x), torch.cat(preds)


def weight_norm(model):
    """Global L2 norm of all weight tensors (no biases / BN)."""
    return float(sum((p ** 2).sum() for n, p in model.named_parameters()
                     if p.ndim > 1) ** 0.5)


def train_model(model, xtr, ytr, xva, yva, epochs=15, lr=1e-3, bs=128, wd=0.0,
                augment=None, verbose=True, n_train_eval=10000, ckpt=None):
    """Adam (wd = coupled L2 penalty). Constant LR (no scheduler) so that overfitting
    is not hidden by LR decay. Train metrics are computed in eval mode on a fixed
    subset of the training set (so dropout does not distort them).
    ckpt: optional file path; the state is saved after every epoch and a run that was
    interrupted resumes from it (added for the long CPU runs of Tasks 3-4)."""
    dev = xtr.device
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    hist = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc",
                            "epoch_time", "w_norm"]}
    xs, ys = xtr[:n_train_eval], ytr[:n_train_eval]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = 0
    if ckpt is not None and os.path.exists(ckpt):
        st = torch.load(ckpt, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        hist, start = st["hist"], st["epoch"]
        torch.set_rng_state(st["rng"])
        if dev.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"])
        if verbose:
            print(f"  resumed from {ckpt} after epoch {start}", flush=True)
    for ep in range(start, epochs):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(xtr), device=dev)
        for i in range(0, len(xtr), bs):
            idx = perm[i:i + bs]
            xb, yb = xtr[idx], ytr[idx]
            if augment is not None:
                xb = augment(xb)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        hist["epoch_time"].append(time.time() - t0)
        tl, ta, _ = evaluate(model, xs, ys)
        vl, va, _ = evaluate(model, xva, yva)
        for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc", "w_norm"],
                        [tl, ta, vl, va, weight_norm(model)]):
            hist[k].append(v)
        if verbose:
            print(f"  ep {ep+1:3d}/{epochs} | train {tl:.3f}/{ta:.3f} | "
                  f"val {vl:.3f}/{va:.3f} | {hist['epoch_time'][-1]:.1f}s", flush=True)
        if ckpt is not None:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), hist=hist,
                            epoch=ep + 1, rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state() if dev.type == "cuda" else None),
                       ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
    hist["peak_gpu_mb"] = (torch.cuda.max_memory_allocated() / 1e6
                           if dev.type == "cuda" else None)
    return hist
