import torch
import torch.nn as nn

# ─────────────────────────────────────────────────────────────────
# PRACTICE 3 — Spatial Attention: Step 3
# Goal: Learn how we APPLY the spatial attention map back to x
#       i.e., element-wise multiplication (scaling spatial regions)
# ─────────────────────────────────────────────────────────────────

# Fake feature map: Batch=1, Channels=64, Height=8, Width=8
x = torch.randn(1, 64, 8, 8)
print("Original x shape:", x.shape)     # (1, 64, 8, 8)

# Simulate a spatial attention map (1 channel, same H×W)
# In real CBAM, this comes from the sigmoid output of the conv layer
attn_map = torch.rand(1, 1, 8, 8)       # values in [0, 1]
print("Attention map shape:", attn_map.shape)  # (1, 1, 8, 8)

# ── Broadcasting multiplication ───────────────────────────────────
# attn_map shape: (1,  1, 8, 8)
# x         shape: (1, 64, 8, 8)
# PyTorch broadcasts attn_map across ALL 64 channels automatically
# Each channel pixel is scaled by the same attention weight at (i,j)
out = x * attn_map
print("Output shape:", out.shape)       # (1, 64, 8, 8)

# ── Verify: Check a single spatial position ───────────────────────
# Let's confirm pixel (0,0) in every channel is scaled by attn_map[0,0,0,0]
scale  = attn_map[0, 0, 0, 0].item()
before = x[0, :, 0, 0]                 # all 64 channels at (0,0)
after  = out[0, :, 0, 0]
print(f"\nAttention weight at (0,0): {scale:.4f}")
print("Are channels scaled correctly?", torch.allclose(after, before * scale))

# KEY IDEA:
# Strong attention (close to 1) → that region passes through unchanged
# Weak attention  (close to 0) → that region is suppressed
