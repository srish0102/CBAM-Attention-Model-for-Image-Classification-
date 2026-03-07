# Creating a PyTorch Model
import torch
import torch.nn as nn

# 1. We name our Toolbox and tell it to behave like a standard PyTorch Module
class MyTinyModel(nn.Module):
    
    # 2. Buy the tools!
    def __init__(self):
        super().__init__() # This line is mandatory magic to setup the toolbox
        
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.flatten = nn.Flatten()

    # 3. Use the tools! (x is our incoming image tensor)
    def forward(self, x):
        # The image goes into the pooler...
        x = self.pool(x)
        
        # Then the pooled image goes into the flattener...
        x = self.flatten(x)
        
        # Send the final result out!
        return x

# --- 4. USE THE MODEL OUTSIDE THE CLASS! ---
my_image = torch.rand(1, 4, 4)
print("Original Shape:", my_image.shape)

model = MyTinyModel()
output = model(my_image)

print("Output Shape:", output.shape)
print(output)
