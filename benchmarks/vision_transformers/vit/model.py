from __future__ import annotations
import torch
import torch.nn as nn
import torch
from torch import nn
from torch.nn import Module, ModuleList

from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class ViTClassification(nn.Module):
    def __init__(
        self,
        image_size,
        patch_size,
        channels,
        dim,
        depth,
        heads,
        mlp_dim,
        dropout,
        emb_dropout,
        pool,              # 池化方式：'cls' 或 'mean'
        num_classes            # 分类类别数（0, 1, 2）
    ):
        super().__init__()
        
        # 创建 ViT 主干网络
        # 将 num_classes 设置为分类类别数
        self.vit = ViT(
            image_size=image_size,      # 特征图尺寸
            patch_size=patch_size,      # Patch 大小
            num_classes=num_classes,    # 输出维度=3（三分类任务）
            dim=dim,                    # Transformer 嵌入维度
            depth=depth,                # Transformer 层数
            heads=heads,                # 注意力头数
            mlp_dim=mlp_dim,           # MLP 隐藏层维度
            pool=pool,                  # 池化方式
            channels=channels,          # 输入通道数（7个股票特征）
            dim_head=64,               # 每个注意力头的维度（固定为64）
            dropout=dropout,            # Dropout 概率
            emb_dropout=emb_dropout    # Embedding Dropout 概率
        )

    def forward(self, x):
        logits = self.vit(x)
        return logits
    
    def predict(self, x):
        logits = self.forward(x)
        return torch.argmax(logits, dim=-1)


# ============ Vit源代码 ============

def pair(t):
    return t if isinstance(t, tuple) else (t, t)

class FeedForward(Module):
    def __init__(self, dim, hidden_dim, dropout = 0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),            
            nn.Linear(dim, hidden_dim),     
            nn.GELU(),                       
            nn.Dropout(dropout),             
            nn.Linear(hidden_dim, dim),      
            nn.Dropout(dropout)              
        )

    def forward(self, x):
        return self.net(x)

class Attention(Module):
    def __init__(self, dim, heads = 8, dim_head = 64, dropout = 0.):
        super().__init__()
        inner_dim = dim_head *  heads  
        project_out = not (heads == 1 and dim_head == dim)  
        self.heads = heads
        self.scale = dim_head ** -0.5  
        self.norm = nn.LayerNorm(dim) 
        self.attend = nn.Softmax(dim = -1) 
        self.dropout = nn.Dropout(dropout)   
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias = False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        x = self.norm(x)  
        qkv = self.to_qkv(x).chunk(3, dim = -1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h = self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.attend(dots)
        attn = self.dropout(attn)  
        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)

class Transformer(Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout = 0.):
        super().__init__()
        self.norm = nn.LayerNorm(dim)  
        self.layers = ModuleList([])   

        # 构建 depth 层 Transformer Block
        for _ in range(depth):
            self.layers.append(ModuleList([
                Attention(dim, heads = heads, dim_head = dim_head, dropout = dropout), 
                FeedForward(dim, mlp_dim, dropout = dropout)  
            ]))

    def forward(self, x):
   
        for attn, ff in self.layers:
            x = attn(x) + x 
            x = ff(x) + x    

        return self.norm(x) 

class ViT(Module):
    def __init__(self, *, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, pool = 'cls', channels = 3, dim_head = 64, dropout = 0., emb_dropout = 0.):
        super().__init__()
        image_height, image_width = pair(image_size)
        patch_height, patch_width = pair(patch_size)
        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'
        num_patches = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = channels * patch_height * patch_width
        assert pool in {'cls', 'mean'}, 'pool type must be either cls (cls token) or mean (mean pooling)'
        num_cls_tokens = 1 if pool == 'cls' else 0 
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1 = patch_height, p2 = patch_width),
            nn.LayerNorm(patch_dim),     
            nn.Linear(patch_dim, dim),    
            nn.LayerNorm(dim),          
        )
        self.cls_token = nn.Parameter(torch.randn(num_cls_tokens, dim))
        self.pos_embedding = nn.Parameter(torch.randn(num_patches + num_cls_tokens, dim))
        self.dropout = nn.Dropout(emb_dropout)  
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim, dropout)
        self.pool = pool  
        self.to_latent = nn.Identity()  
        self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self, img):
        batch = img.shape[0] 
        x = self.to_patch_embedding(img)  
        cls_tokens = repeat(self.cls_token, '... d -> b ... d', b = batch) 
        x = torch.cat((cls_tokens, x), dim = 1)  
        seq = x.shape[1]  
        x = x + self.pos_embedding[:seq]  
        x = self.dropout(x)  
        x = self.transformer(x)  
        x = x.mean(dim = 1) if self.pool == 'mean' else x[:, 0]
        x = self.to_latent(x)  
        return self.mlp_head(x) 
