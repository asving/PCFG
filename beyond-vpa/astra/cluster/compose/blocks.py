import torch
from torch import nn
from torch.nn import functional as F

class Block(nn.Module):
    def __init__(self,d,heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d))
        self.out = nn.Linear(d,d)
        self.mlp = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,4*d),nn.GELU(),nn.Linear(4*d,d))

    def forward(self,x):
        b,t,d = x.shape
        q,k,v = self.qkv(x).reshape(b,t,3,self.heads,d//self.heads).permute(2,0,3,1,4)
        h = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x+self.out(h.transpose(1,2).reshape(b,t,d))
        return x+self.mlp(x)


class Model(nn.Module):
    def __init__(self,p,d,layers,heads):
        super().__init__()
        self.offset = p.offset
        self.tok = nn.Embedding(p.vocab,d)
        self.pos = nn.Embedding(p.t+p.offset,d)
        self.blocks = nn.Sequential(*[Block(d,heads) for _ in range(layers)])
        self.readout = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,p.k))

    def forward(self,x):
        return self.readout(self.blocks(self.tok(x)+self.pos.weight)[:,self.offset:])


