from pathlib import Path

import torch
from torch.nn import functional as F

from lichao import TinyLanguageModel


data_path = 'data/input.txt'
steps = 200
batch_size = 8
block_size = 32
embed_dim = 32
num_heads = 2
num_layers = 1
eval_every = 50
learning_rate = 0.003
device = 'mps'
seed = 6969


def main():
    torch.manual_seed(seed)
    text = Path(data_path).read_text(encoding='utf-8')
    chars = sorted(set(text))
    vocabulary = {char: index for index, char in enumerate(chars)}
    tokens = torch.tensor([vocabulary[char] for char in text], dtype=torch.long)
    split = int(0.9 * len(tokens))
    train_data = tokens[:split]
    val_data = tokens[split:]

    def batch(data):
        starts = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([data[start:start + block_size] for start in starts])
        y = torch.stack([data[start + 1:start + block_size + 1] for start in starts])
        return x.to(device), y.to(device)

    val_x, val_y = batch(val_data)
    model = TinyLanguageModel(
        len(chars), embed_dim, num_heads, num_layers, block_size
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    for step in range(1, steps + 1):
        x, y = batch(train_data)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                val_loss = F.cross_entropy(model(val_x).flatten(0, 1), val_y.flatten())
            model.train()
            print(f'step={step}/{steps} train={loss.item():.4f} validation={val_loss.item():.4f}')

    torch.save({'model': model.state_dict(), 'chars': chars}, 'model.pt')
    model.eval()
    generated = torch.zeros((1, 1), dtype=torch.long, device=device)
    with torch.no_grad():
        for _ in range(200):
            logits = model(generated[:, -block_size:])[:, -1]
            next_token = torch.multinomial(logits.softmax(-1), 1)
            generated = torch.cat((generated, next_token), dim=1)
    print(''.join(chars[token] for token in generated[0, 1:].tolist()))


if __name__ == '__main__':
    main()
