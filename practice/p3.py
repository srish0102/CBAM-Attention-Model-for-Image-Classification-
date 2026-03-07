import torch
import torch.nn as nn

# Let's pretend this is the tiny 1x2x2 output from our MaxPool earlier
shrunk_image = torch.tensor([[[0.9, 0.8], 
                              [0.7, 0.6]]])

print("Shape BEFORE Flatten:", shrunk_image.shape)
print(shrunk_image)

# Create the Flatten machine
my_flattener = nn.Flatten()

# Run our tiny grid through the flattener!
flat_image = my_flattener(shrunk_image)

print("\n--- AFTER FLATTEN ---\n")
print("Shape AFTER Flatten:", flat_image.shape)
print(flat_image)
