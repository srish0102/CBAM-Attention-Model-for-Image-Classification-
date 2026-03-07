import torch

# ─────────────────────────────────────────────────────────────────
# PRACTICE 1 — Spatial Attention: Step 1
# Goal: Understand how we compress channels into 2 maps
#       using torch.max and torch.mean along dim=1
# ─────────────────────────────────────────────────────────────────

# Imagine a feature map: Batch=1, Channels=64, Height=8, Width=8
x = torch.randn(1, 64, 8, 8)
print("Input shape:", x.shape)   # (1, 64, 8, 8)

# ── Average along the channel dimension (dim=1) ──────────────────
# keepdim=True keeps the shape as (1, 1, 8, 8) instead of (1, 8, 8)
avg_out = torch.mean(x, dim=1, keepdim=True)
print("After mean (avg_out):", avg_out.shape)  # (1, 1, 8, 8)

# ── Max along the channel dimension (dim=1) ──────────────────────
# torch.max returns (values, indices) — we only want values [0]
max_out, _ = torch.max(x, dim=1, keepdim=True)
print("After max  (max_out):", max_out.shape)  # (1, 1, 8, 8)

# ── Stack/Concatenate both maps along channel dim ────────────────
combined = torch.cat([avg_out, max_out], dim=1)
print("After cat  (combined):", combined.shape)  # (1, 2, 8, 8)

# KEY IDEA: We now have 2 channels (average channel + max channel)
# This 2-channel tensor is the input to our spatial attention conv layer!
