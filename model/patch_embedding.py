import torch
import torch.nn as nn
from einops import rearrange

# I wanna do the ViT-Base, with patch size 16 even though on the paper the best performance vit seems like the ViT-H/14

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768): # Table1, Hidden size D is the embed_dim
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2 # In 3.1, N = HW/P^2
        self.patch_dim = in_channels * patch_size * patch_size # (P^2 x C)
        self.proj = nn.Linear(self.patch_dim, embed_dim) # (P^2 x C) -> D cuz flatten -> lin proj

    def forward(self, x): # here, x = [B, 3, 224, 224] where B = batch size
        x = rearrange(x, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=16, p2=16) # much easier by using einops instead of doing transpose, x.view etc
        # now, x = [B, 196, 768] # h=w=14
        x = self.proj(x) 
        return x



