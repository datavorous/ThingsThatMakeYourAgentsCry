import heapq

import torch


def rdp_indices(points, keep_count):
    selected = [0, len(points) - 1]
    segments = []

    def push_segment(left, right):
        if right - left <= 1:
            return
        delta = points[left + 1:right] - points[left]
        direction = points[right] - points[left]
        length_squared = direction.square().sum()
        if length_squared.item() == 0:
            distances = delta.norm(dim=1)
        else:
            projection = ((delta * direction).sum(dim=1) / length_squared).clamp(0, 1)
            distances = (delta - projection[:, None] * direction).norm(dim=1)
        distance, relative_index = distances.max(dim=0)
        split = left + 1 + relative_index.item()
        heapq.heappush(segments, (-distance.item(), left, right, split))

    push_segment(0, len(points) - 1)
    while len(selected) < keep_count:
        _, left, right, split = heapq.heappop(segments)
        selected.append(split)
        push_segment(left, split)
        push_segment(split, right)
    return torch.tensor(sorted(selected), dtype=torch.long)
