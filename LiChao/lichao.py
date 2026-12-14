import torch
from torch import nn


class _LiChaoTree:
    def __init__(self, coordinates, slopes, intercepts):
        self.coordinates = coordinates
        self.slopes = slopes
        self.intercepts = intercepts
        self.lines = [-1] * (4 * len(coordinates))

    def better(self, line, other, coordinate):
        if other == -1:
            return True
        score = self.slopes[line] * coordinate + self.intercepts[line]
        other_score = self.slopes[other] * coordinate + self.intercepts[other]
        return score > other_score or (score == other_score and line < other)

    def insert(self, line):
        node = 1
        left, right = 0, len(self.coordinates) - 1
        while True:
            if self.lines[node] == -1:
                self.lines[node] = line
                return
            middle = (left + right) // 2
            wins_left = self.better(line, self.lines[node], self.coordinates[left])
            wins_middle = self.better(line, self.lines[node], self.coordinates[middle])
            if wins_middle:
                self.lines[node], line = line, self.lines[node]
            if left == right:
                return
            if wins_left != wins_middle:
                node, right = 2 * node, middle
            else:
                node, left = 2 * node + 1, middle + 1

    def query(self, coordinate):
        node = 1
        left, right = 0, len(self.coordinates) - 1
        best = -1
        while True:
            line = self.lines[node]
            if line != -1 and self.better(line, best, coordinate):
                best = line
            if left == right:
                return best
            middle = (left + right) // 2
            if coordinate <= self.coordinates[middle]:
                node, right = 2 * node, middle
            else:
                node, left = 2 * node + 1, middle + 1


def li_chao_select(q, k, bias):
    queries = q.detach().cpu().tolist()
    slopes = k.detach().cpu().tolist()
    intercepts = bias.detach().cpu().tolist()
    selections = []
    for batch_queries, batch_slopes, batch_intercepts in zip(queries, slopes, intercepts):
        batch_selected = []
        for head_queries, head_slopes, head_intercepts in zip(
            batch_queries, batch_slopes, batch_intercepts
        ):
            tree = _LiChaoTree(sorted(set(head_queries)), head_slopes, head_intercepts)
            selected = []
            for token_index, coordinate in enumerate(head_queries):
                tree.insert(token_index)
                selected.append(tree.query(coordinate))
            batch_selected.append(selected)
        selections.append(batch_selected)
    return torch.tensor(selections, dtype=torch.long, device=q.device)


def li_chao_attention(q, k, bias, v):
    selected = li_chao_select(q, k, bias).unsqueeze(-1).expand_as(v)
    hard_output = v.gather(2, selected)
    scores = q.unsqueeze(-1) * k.unsqueeze(-2) + bias.unsqueeze(-2)
    time = q.size(-1)
    causal = torch.ones(time, time, dtype=torch.bool, device=q.device).tril()
    scores = scores.masked_fill(~causal, float('-inf'))
    soft_output = scores.softmax(dim=-1) @ v
    return hard_output.detach() + (soft_output - soft_output.detach())


class LiChaoAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.query = nn.Linear(embed_dim, num_heads)
        self.key = nn.Linear(embed_dim, num_heads)
        self.bias = nn.Linear(embed_dim, num_heads)
        self.value = nn.Linear(embed_dim, embed_dim)
        self.output = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):
        batch, time, channels = x.shape
        q = self.query(x).transpose(1, 2)
        k = self.key(x).transpose(1, 2)
        bias = self.bias(x).transpose(1, 2)
        v = self.value(x).view(batch, time, self.num_heads, self.head_dim).transpose(1, 2)
        attended = li_chao_attention(q, k, bias, v)
        return self.output(attended.transpose(1, 2).reshape(batch, time, channels))


class Block(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(embed_dim)
        self.attention = LiChaoAttention(embed_dim, num_heads)
        self.ff_norm = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim),
        )

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.ff(self.ff_norm(x))


class TinyLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, num_heads=2, num_layers=1, block_size=32):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)
        self.position_embedding = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.Sequential(*(Block(embed_dim, num_heads) for _ in range(num_layers)))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size)

    def forward(self, tokens):
        positions = torch.arange(tokens.size(1), device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        return self.head(self.norm(self.blocks(x)))
