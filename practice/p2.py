import torch
import torch.nn as nn  # The neural network toolkit

# 1. Create our 1x4x4 image
my_image = torch.rand(1, 4, 4)
print("Original Shape:", my_image.shape)
print(my_image)

# 2. Create our MaxPool "magnifying glass"
# kernel_size=2 tells it to look at a 2x2 block at a time
my_pooler = nn.MaxPool2d(kernel_size=2)

# 3. Run the image through the pooler!
shrunk_image = my_pooler(my_image)

print("\n--- AFTER POOLING ---\n")
print("New Shape:", shrunk_image.shape)
print(shrunk_image)
