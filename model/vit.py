import torch
import torch.nn as nn
from model.patch_embedding import PatchEmbedding

class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, num_classes=10, embed_dim=768, num_head=12, depth=12, mlp_dim=3072, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.num_patches

        # Class token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        # Positional Embedding
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches+1, embed_dim))

        # Transformer Encoder block
        encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_head,
                dim_feedforward=mlp_dim,
                dropout=dropout,
                batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        

        # Classifier head 
        self.mlp_head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x) # [B, 196, D]
        
        cls_tokens = self.cls_token.expand(B, -1, -1) # [B, 1, D]
        x = torch.cat((cls_tokens, x), dim=1) # [B, 197, D]

        x = x + self.pos_embed 

        x = self.encoder(x)

        cls_out = x[:, 0]
        return self.mlp_head(cls_out)


