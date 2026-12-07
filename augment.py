"""Batched data augmentation for CIFAR-10 tensors (used in Task 3 and Task 4).

Every transformation is written as an affine warp of the image:
    random crop   = pad by `pad` pixels and crop 32x32 again = random shift of up to +-pad px
    rotation      = random angle in [-max_deg, +max_deg]
    zoom / resize = random scale factor in `zoom` (> 1 zooms in, < 1 zooms out)
    h/v flip      = mirror the x / y axis with probability p_flip
All transformations of an image are combined into one 2x3 matrix and applied to the whole
batch with a single bilinear `grid_sample` call, so the images are resampled only once and
the augmentation runs on the same device as the training (GPU or CPU). Each image in the
batch gets its own random parameters.
Pixels that come from outside the original image are set to 0. The images are already
normalized, so 0 is the dataset-mean colour (grey), as if the image was padded with the mean.
"""
import torch
import torch.nn.functional as F

ALL_OPS = ("crop", "rotate", "zoom", "hflip", "vflip")


def warp(x, tx=None, ty=None, angle=None, scale=None, fx=None, fy=None):
    """Apply an affine warp to a batch x (N, C, H, W).
    tx, ty: shift in pixels (content moves right / down); angle: degrees (counter-clockwise
    on screen); scale: zoom factor; fx, fy: +1 or -1 (-1 = flip). Each argument is a scalar
    or a tensor of shape (N,); None means identity."""
    N, _, H, W = x.shape
    dev, dt = x.device, x.dtype

    def vec(v, default):
        v = default if v is None else v
        return torch.as_tensor(v, device=dev, dtype=dt).expand(N)

    tx, ty = vec(tx, 0.0), vec(ty, 0.0)
    a = torch.deg2rad(vec(angle, 0.0))
    s, fx, fy = vec(scale, 1.0), vec(fx, 1.0), vec(fy, 1.0)
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    # affine_grid maps OUTPUT coordinates to the INPUT location that is sampled:
    #   p_in = R(a) * diag(fx, fy) / s * p_out - t
    # (y points down in image coordinates, so this turns the content counter-clockwise)
    theta = torch.stack([
        torch.stack([cos * fx, -sin * fy, -2 * tx / W], 1),
        torch.stack([sin * fx, cos * fy, -2 * ty / H], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


class Augment:
    """Callable augmentation: aug(x) returns a randomly transformed copy of the batch x."""

    def __init__(self, ops=("crop", "rotate", "zoom", "hflip"), pad=4, max_deg=15.0,
                 zoom=(0.9, 1.2), p_flip=0.5):
        unknown = set(ops) - set(ALL_OPS)
        assert not unknown, f"unknown ops: {unknown}"
        self.ops, self.pad, self.max_deg = tuple(ops), pad, max_deg
        self.zoom, self.p_flip = zoom, p_flip

    def sample(self, n, device="cpu"):
        """Random parameters for n images (only for the enabled ops)."""
        p = {}
        if "crop" in self.ops:  # integer shift = exact random crop of the padded image
            p["tx"] = torch.randint(-self.pad, self.pad + 1, (n,), device=device).float()
            p["ty"] = torch.randint(-self.pad, self.pad + 1, (n,), device=device).float()
        if "rotate" in self.ops:
            p["angle"] = (torch.rand(n, device=device) * 2 - 1) * self.max_deg
        if "zoom" in self.ops:
            lo, hi = self.zoom
            p["scale"] = lo + torch.rand(n, device=device) * (hi - lo)
        for op, key in (("hflip", "fx"), ("vflip", "fy")):
            if op in self.ops:
                p[key] = 1 - 2 * (torch.rand(n, device=device) < self.p_flip).float()
        return p

    def __call__(self, x):
        if not self.ops:
            return x
        return warp(x, **self.sample(len(x), x.device))

    def __repr__(self):
        return (f"Augment(ops={self.ops}, pad={self.pad}, max_deg={self.max_deg}, "
                f"zoom={self.zoom}, p_flip={self.p_flip})")
