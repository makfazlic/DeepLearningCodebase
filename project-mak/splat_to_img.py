import math
import numpy as np
import torch
import imageio.v2 as imageio
from plyfile import PlyData

from gsplat.rendering import rasterization  # gsplat API

def look_at(eye, target, up=(0, 1, 0)):
    """Return world->cam 4x4 view matrix (OpenGL-style look-at, then adapted)."""
    eye = np.array(eye, dtype=np.float32)
    target = np.array(target, dtype=np.float32)
    up = np.array(up, dtype=np.float32)

    forward = target - eye
    forward /= np.linalg.norm(forward) + 1e-8

    right = np.cross(forward, up)
    right /= np.linalg.norm(right) + 1e-8

    true_up = np.cross(right, forward)

    # Camera-to-world (c2w)
    c2w = np.eye(4, dtype=np.float32)
    c2w[:3, 0] = right
    c2w[:3, 1] = true_up
    c2w[:3, 2] = forward
    c2w[:3, 3] = eye

    # World-to-camera (w2c)
    w2c = np.linalg.inv(c2w)
    return w2c

def fov_to_focal(fov_degrees, size_px):
    fov = math.radians(fov_degrees)
    return 0.5 * size_px / math.tan(0.5 * fov)

def load_gs_ply(path, device="cuda"):
    ply = PlyData.read(path)
    v = ply["vertex"].data
    names = v.dtype.names

    def col(name): return np.asarray(v[name], dtype=np.float32)

    means = np.stack([col("x"), col("y"), col("z")], axis=1)

    # In many 3DGS PLYs these are stored as LOG-scales and LOGIT-opacity.
    scales = np.stack([col("scale_0"), col("scale_1"), col("scale_2")], axis=1)
    scales = np.exp(scales)  # common for 3DGS PLYs (log-scale)

    opacities = col("opacity")
    opacities = 1.0 / (1.0 + np.exp(-opacities))  # sigmoid(logit)

    # Quaternions in gsplat are (w, x, y, z). The docs say wxyz. :contentReference[oaicite:1]{index=1}
    quats = np.stack([col("rot_0"), col("rot_1"), col("rot_2"), col("rot_3")], axis=1)

    # Colors: either rgb exists OR SH coefficients exist (f_dc_* / f_rest_*)
    if all(k in names for k in ("red", "green", "blue")):
        colors = np.stack([col("red"), col("green"), col("blue")], axis=1) / 255.0
        sh_degree = None
    else:
        # 3DGS-style SH: f_dc_0..2 and optionally f_rest_*
        dc = np.stack([col("f_dc_0"), col("f_dc_1"), col("f_dc_2")], axis=1)  # [N,3]

        rest_names = [n for n in names if n.startswith("f_rest_")]
        rest_names.sort(key=lambda s: int(s.split("_")[-1]) if s.split("_")[-1].isdigit() else 0)

        if len(rest_names) == 0:
            # DC-only SH => degree 0
            colors = dc[:, None, :]   # [N,1,3]
            sh_degree = 0
        else:
            rest = np.stack([col(n) for n in rest_names], axis=1)  # [N, 3*(K-1)]
            K_minus_1 = rest.shape[1] // 3
            K = K_minus_1 + 1
            deg = int(round(math.sqrt(K) - 1))
            assert (deg + 1) ** 2 == K, f"Could not infer SH degree from K={K}"

            rest = rest.reshape(-1, 3, K_minus_1).transpose(0, 2, 1)  # [N, K-1, 3]
            colors = np.concatenate([dc[:, None, :], rest], axis=1)     # [N, K, 3]
            sh_degree = deg

    # to torch
    t = lambda a: torch.from_numpy(a).to(device=device, dtype=torch.float32)
    return t(means), t(quats), t(scales), t(opacities), t(colors), sh_degree

def main():
    ply_path = ("marie_curie_gpt.ply")
    out_path = "out2.png"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- Choose your camera here ----
    W, H = 1280, 720
    fov_x_deg = 60.0
    fx = fy = fov_to_focal(fov_x_deg, W)
    cx, cy = W * 0.5, H * 0.5

    K = np.array([[fx, 0,  cx],
                  [0,  fy, cy],
                  [0,  0,  1]], dtype=np.float32)

    # View: camera at 'eye' looking at 'target'
    eye    = (0.0, 0.0, 2.0)
    target = (0.0, 0.0, 0.0)
    up     = (0.0, 1.0, 0.0)

    viewmat = look_at(eye, target, up)  # world->cam

    # rotate 180° around camera X to fix upside-down
    viewmat[:3, 1] *= -1  # flip Y axis
    means, quats, scales, opacities, colors, sh_degree = load_gs_ply(ply_path, device=device)

    # gsplat expects batched cameras: [C,4,4] and [C,3,3]
    viewmats = torch.from_numpy(viewmat)[None].to(device=device)
    Ks = torch.from_numpy(K)[None].to(device=device)

    # Render
    # rasterization returns (rgb, alpha, depth, ...) depending on settings; first is image. :contentReference[oaicite:2]{index=2}
    rendered, alpha, *_ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=W,
        height=H,
        sh_degree=sh_degree,
        render_mode="RGB",
        packed=True,
    )

    rgb = rendered[0].clamp(0, 1).detach().cpu().numpy()   # (H, W, 3)

    a = alpha[0].clamp(0, 1).detach().cpu().numpy()        # could be (H,W) or (H,W,1) or (H,W,1,1)
    a = np.squeeze(a)                                      # -> (H, W)
    a = a[..., None]                                       # -> (H, W, 1)

    white = np.ones_like(rgb)                              # (H, W, 3)
    rgb_white_bg = rgb * a + white * (1.0 - a)

    imageio.imwrite(out_path, (rgb_white_bg * 255).astype(np.uint8))
    print("Wrote", out_path)

if __name__ == "__main__":
    main()



