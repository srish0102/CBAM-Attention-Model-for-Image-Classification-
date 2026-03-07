import torch
import torch.nn as nn

# ═════════════════════════════════════════════════════════════════════════════
#  MAIN CODE — Spatial Attention Module (Full CBAM-style Implementation)
#  ─────────────────────────────────────────────────────────────────────────
#  What spatial attention does:
#    Channel attention answers → "WHAT to focus on" (which features matter)
#    Spatial attention answers → "WHERE to focus"   (which locations matter)
#
#  Pipeline (for one input feature map x of shape [B, C, H, W]):
#
#    x  ──┬── AvgPool(dim=1) ──┐
#          │                   ├── cat → [B, 2, H, W] → Conv2d → Sigmoid → M_s
#          └── MaxPool(dim=1) ──┘
#
#    output = x  ⊗  M_s        (element-wise, M_s broadcast over C channels)
# ═════════════════════════════════════════════════════════════════════════════


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module as described in CBAM (Woo et al., ECCV 2018).

    Args:
        kernel_size (int): Size of the convolutional kernel (default 7).
                           Must be an odd number so padding keeps H×W the same.
    """

    def __init__(self, kernel_size: int = 7):
        super(SpatialAttention, self).__init__()

        assert kernel_size % 2 == 1, "kernel_size must be odd for same-padding"
        padding = kernel_size // 2   # e.g. k=7 → padding=3

        # Only ONE learnable layer: 2-in → 1-out convolution
        self.conv = nn.Conv2d(
            in_channels  = 2,
            out_channels = 1,
            kernel_size  = kernel_size,
            padding      = padding,
            bias         = False   # no bias — sigmoid handles the scale
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : Input feature map  — shape (B, C, H, W)
        Returns:
            out: Spatially-attended feature map — shape (B, C, H, W)
        """
        # ── Step 1: Channel-wise descriptors ─────────────────────────────────
        # Average across all C channels → (B, 1, H, W)
        avg_out = torch.mean(x, dim=1, keepdim=True)

        # Max across all C channels     → (B, 1, H, W)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # ── Step 2: Concatenate into a 2-channel descriptor ──────────────────
        # Stacking gives the conv a richer spatial description per pixel
        combined = torch.cat([avg_out, max_out], dim=1)  # (B, 2, H, W)

        # ── Step 3: Learn a spatial attention map ────────────────────────────
        # Conv collapses 2 channels → 1, same H×W preserved by padding
        attn_map = self.sigmoid(self.conv(combined))      # (B, 1, H, W)

        # ── Step 4: Scale x by the attention map ─────────────────────────────
        # Broadcasting: (B,1,H,W) × (B,C,H,W) → (B,C,H,W)
        # Locations with high score (≈1) are kept; low score (≈0) are suppressed
        return x * attn_map


# ─────────────────────────────────────────────────────────────────────────────
#  Test / Demo
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.manual_seed(42)

    # ── Create a dummy feature map ────────────────────────────────────────────
    # Batch=2 images, 64 feature channels, 32×32 spatial resolution
    x = torch.randn(2, 64, 32, 32)
    print("=" * 55)
    print("  Spatial Attention — Shape Check")
    print("=" * 55)
    print(f"  Input  shape : {list(x.shape)}")

    # ── Instantiate and run ───────────────────────────────────────────────────
    sa  = SpatialAttention(kernel_size=7)
    out = sa(x)
    print(f"  Output shape : {list(out.shape)}")
    assert out.shape == x.shape, "Output shape must equal input shape!"
    print("  ✓ Shape preserved correctly\n")

    # ── Inspect the internal attention map ───────────────────────────────────
    avg_out         = torch.mean(x, dim=1, keepdim=True)
    max_out, _      = torch.max(x,  dim=1, keepdim=True)
    combined        = torch.cat([avg_out, max_out], dim=1)
    attn_map        = sa.sigmoid(sa.conv(combined))

    print(f"  Attention map shape  : {list(attn_map.shape)}")
    print(f"  Attention map min    : {attn_map.min().item():.4f}  (should be ≥ 0)")
    print(f"  Attention map max    : {attn_map.max().item():.4f}  (should be ≤ 1)")
    print(f"  Attention map mean   : {attn_map.mean().item():.4f}")

    # ── Learnable parameter count ─────────────────────────────────────────────
    total_params = sum(p.numel() for p in sa.parameters())
    print(f"\n  Trainable parameters : {total_params}")
    #   = 2 × 1 × 7 × 7 = 98  (just 98 numbers to learn!)

    print("=" * 55)
    print("  Spatial Attention module is working correctly!")
    print("=" * 55)
