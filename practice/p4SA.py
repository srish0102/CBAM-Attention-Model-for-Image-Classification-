import torch
import torch.nn as nn

# ─────────────────────────────────────────────────────────────────
# PRACTICE 4 — Spatial Attention: Step 4
# Goal: Wrap Steps 1-3 together inside an nn.Module skeleton
#       (No actual forward logic yet — fill in the blanks practice)
# ─────────────────────────────────────────────────────────────────

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        
        # The only learnable component: a single Conv2d
        # in_channels  = 2  → [avg_pool result, max_pool result] concatenated
        # out_channels = 1  → one attention weight per spatial location
        # padding      = kernel_size // 2  → same-padding (keeps H, W same)
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # ── Step 1: Channel-wise Average Pooling ─────────────────
        # Compress C channels → 1 channel by averaging across channels
        avg_out = torch.mean(x, dim=1, keepdim=True)   # (B, 1, H, W)
        
        # ── Step 2: Channel-wise Max Pooling ─────────────────────
        # Compress C channels → 1 channel by taking the max across channels
        max_out, _ = torch.max(x, dim=1, keepdim=True) # (B, 1, H, W)
        
        # ── Step 3: Concatenate along channel dimension ───────────
        combined = torch.cat([avg_out, max_out], dim=1) # (B, 2, H, W)
        
        # ── Step 4: Conv + Sigmoid → Spatial Map ─────────────────
        attn = self.sigmoid(self.conv(combined))         # (B, 1, H, W)
        
        # ── Step 5: Element-wise scale x by attention map ────────
        return x * attn                                  # (B, C, H, W)


# ── Quick sanity check ────────────────────────────────────────────
if __name__ == "__main__":
    x   = torch.randn(2, 64, 32, 32)
    sa  = SpatialAttention(kernel_size=7)
    out = sa(x)
    print("Input :", x.shape)    # (2, 64, 32, 32)
    print("Output:", out.shape)  # (2, 64, 32, 32) — shape preserved ✓

    # Show the internal attention map before return
    avg_out   = torch.mean(x, dim=1, keepdim=True)
    max_out,_ = torch.max(x,  dim=1, keepdim=True)
    combined  = torch.cat([avg_out, max_out], dim=1)
    raw_attn  = sa.sigmoid(sa.conv(combined))
    print("Attention map shape:", raw_attn.shape)  # (2, 1, 32, 32)
    print("Attention map range: [{:.4f}, {:.4f}]".format(
          raw_attn.min().item(), raw_attn.max().item()))
