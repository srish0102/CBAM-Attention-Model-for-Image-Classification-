import torch
import torch.nn as nn

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        
        # 1. Define Global Average Pooling (Using parentheses and 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 2. Define Global Max Pooling (Using parentheses and 1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 3. Define the Shared MLP
        # The MLP needs to shrink the channels by 'ratio', then expand back up to 'in_planes'
        # We declare the operations here, but we DON'T pass data through them yet!
        self.fc1   = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2   = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Step 1: Pass 'x' through the average pool and max pool tools
        avg_out = self.avg_pool(x)
        max_out = self.max_pool(x)
        
        # Step 2: Pass both pooled tensors through the Shared MLP
        # Since it is a "Shared" MLP, we pass both avg_out and max_out through the EXACT same layers
        
        # For average pooling output:
        avg_out = self.fc1(avg_out)
        avg_out = self.relu1(avg_out)
        avg_out = self.fc2(avg_out)
        
        # For max pooling output:
        max_out = self.fc1(max_out)
        max_out = self.relu1(max_out)
        max_out = self.fc2(max_out)
        
        # Step 3: Add them together and apply Sigmoid
        out = avg_out + max_out
        out = self.sigmoid(out)
        
        # Output is the channel attention map
        return out

if __name__ == "__main__":
    # Let's create a fake image tensor to test our math!
    # Batch=2, Channels=64, Height=32, Width=32
    test_tensor = torch.randn(2, 64, 32, 32)
    
    # Create our module
    ca = ChannelAttention(in_planes=64)
    
    # Pass the fake image through the forward function
    attention_map = ca(test_tensor)
    
    print("Original Input Shape:", test_tensor.shape)
    print("Attention Map Shape:", attention_map.shape)