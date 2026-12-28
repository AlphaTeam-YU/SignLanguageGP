# 5) الموديل: Conv1D + Transformer على اللاندماركس (3 مسارات: شكل اليد، الحركة والمكان، الوجه)
import torch, torch.nn as nn, torch.nn.functional as F
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class Stem(nn.Module):
    def __init__(self, i, o, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU(), nn.Dropout(p), nn.Linear(o, o))
    def forward(self, x): return self.net(x)

class Block(nn.Module):
    def __init__(self, d, heads, p):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.up = nn.Linear(d, d * 2)
        self.dw = nn.Conv1d(d, d, 5, padding=2, groups=d)
        self.n2 = nn.LayerNorm(d)
        self.down = nn.Linear(d, d)
        self.drop = nn.Dropout(p)
        self.att = nn.TransformerEncoderLayer(d, heads, d * 2, p, activation='gelu', batch_first=True, norm_first=True)
    def forward(self, x):
        a, g = self.up(self.n(x)).chunk(2, -1)
        h = self.dw((a * g.sigmoid()).transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.down(F.gelu(self.n2(h))))
        return self.att(x)

class SignNet(nn.Module):
    def __init__(self, n_classes, cfg, in_hands=362, in_loc=46, in_face=36):
        super().__init__()
        d, p = cfg['dim'], cfg['dropout']
        self.hands = Stem(in_hands, d, p)
        self.loc = Stem(in_loc, d // 2, p)
        self.face = Stem(in_face, d // 4, p)
        self.fuse = nn.Linear(d + d // 2 + d // 4, d)
        self.pos = nn.Parameter(torch.zeros(1, 128, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(d, cfg['heads'], p) for _ in range(cfg['layers'])])
        self.norm = nn.LayerNorm(d)
        self.score = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.Dropout(cfg['head_dropout']), nn.Linear(d * 2, n_classes))
    def forward(self, hands, loc, face):
        x = self.fuse(torch.cat([self.hands(hands), self.loc(loc), self.face(face)], -1))
        x = x + self.pos[:, :x.shape[1]]
        for b in self.blocks: x = b(x)
        x = self.norm(x)
        pooled = (x * self.score(x).softmax(1)).sum(1)
        return self.head(torch.cat([pooled, x.amax(1)], -1))

