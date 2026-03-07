import torch
import torch.nn as nn

# ─────────────────────────────────────────────────────────────────
# PRACTICE 2 — Spatial Attention: Step 2
# Goal: Learn what Conv2d does when input has 2 channels
#       (the combined avg+max map from p1SA.py)
#       and why kernel_size=7 and padding=3 keeps spatial size
# ─────────────────────────────────────────────────────────────────

# From p1SA.py we know the combined map has 2 channels
# Shape: (Batch, 2, H, W)
combined = torch.randn(1, 2, 8, 8)
print("Input to conv:", combined.shape)   # (1, 2, 8, 8)

# ── The Spatial Attention Conv Layer ─────────────────────────────
# in_channels  = 2   (avg-channel + max-channel)
# out_channels = 1   (we want ONE spatial map as output)
# kernel_size  = 7   (large receptive field to see context)
# padding      = 3   (same-padding: keeps H and W unchanged)
# bias=False         (common in attention, sigmoid handles scale)
conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

raw_map = conv(combined)
print("After conv (raw_map):", raw_map.shape)   # (1, 1, 8, 8)

# ── Sigmoid squashes values to [0, 1] ────────────────────────────
sigmoid   = nn.Sigmoid()
attn_map  = sigmoid(raw_map)
print("After sigmoid:", attn_map.shape)         # (1, 1, 8, 8)

# KEY IDEA:
# Each position (i, j) in attn_map now has a value in (0, 1)
# telling the network HOW MUCH attention to pay to that spatial spot.

# ── Why padding = 3 keeps the size? (quick math) ─────────────────
# output_size = (input - kernel + 2*padding) / stride + 1
#             = (8     - 7     + 2*3       ) / 1      + 1
#             = (8 - 7 + 6) / 1 + 1 = 7 + 1 = 8  ✓
print("\nSame spatial size preserved:", raw_map.shape[-2:])  # [8, 8]
