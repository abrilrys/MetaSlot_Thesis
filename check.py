# import torch as pt

# for e in (30, 40, 41, 42):
#     sd = pt.load(f"save_grad/dinosaur_r-voc/42/0543.pth",
#                  map_location="cpu", weights_only=True)
#     w = sd["m.aggregat.vq.codebook.templat.weight"].float()
#     n = w.norm(dim=-1)
#     print(e, "proto norm med/max:", float(n.median()), float(n.max()),
#           "| inf:", int(pt.isinf(w).sum()), "nan:", int(pt.isnan(w).sum()))
#     b = sd["m.aggregat.vq.latent_buffer"].float()
#     bn = b.norm(dim=-1)



# import torch as pt
# p = "save_grad/dinosaur_r-voc/42/1086.pth"   # set the real file name
# sd = pt.load(p, map_location="cpu", weights_only=True)
# if isinstance(sd, dict) and "state_dict" in sd:
#     sd = sd["state_dict"]
# print(len(sd), "tensores")
# print([k for k in sd if "templat" in k or "latent" in k or "codebook" in k])

# check every tensor for NaN and Inf
# for k, v in sd.items():
#     if pt.is_tensor(v) and v.is_floating_point():
#         n, i = int(pt.isnan(v).sum()), int(pt.isinf(v).sum())
#         if n or i:
#             print(f"{k:65s} {str(tuple(v.shape)):18s} nan={n} inf={i}")


import torch as pt
def norms(p):
    sd = pt.load(p, map_location="cpu", weights_only=True)
    return {k: float(v.float().norm()) for k, v in sd.items()
            if pt.is_tensor(v) and v.is_floating_point() and v.numel() > 1}

g = norms("save_grad/dinosaur_r-voc/42/0543.pth")
b = norms("save/dinosaur_r-voc/42/0543.pth")      # set the real baseline
for k in sorted(g):
    if k in b and "codebook" not in k and "buffer" not in k:
        print(f"{g[k] / (b[k] + 1e-12):9.2f}x  {k}")