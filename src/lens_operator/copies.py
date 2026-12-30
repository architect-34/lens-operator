"""Find augmented copies of the same mass map or galaxy.

The authors' augmentation uses quarter turns, whole-pixel shifts and, for mass
maps, a constant factor. A square window centred on the brightest pixel moves
with the map, so its sorted values divided by their maximum are the same for
every copy, as long as the window stays inside the map.
"""

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def fingerprint(maps: torch.Tensor, half: int, features: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (B, features) descriptors and whether each window fits in its map."""
    b, n = maps.shape[0], maps.shape[-1]
    peak = maps.flatten(1).argmax(1)
    row, col = peak // n, peak % n
    fits = (row >= half) & (row < n - half) & (col >= half) & (col < n - half)
    padded = torch.nn.functional.pad(maps, (half,) * 4)
    offset = torch.arange(2 * half + 1, device=maps.device)
    batch = torch.arange(b, device=maps.device)[:, None, None]
    window = padded[batch, row[:, None, None] + offset[None, :, None], col[:, None, None] + offset[None, None, :]]
    values = window.flatten(1).sort(dim=1).values
    values = values / values[:, -1:]
    pick = torch.linspace(0, values.shape[1] - 2, features, device=maps.device).round().long()
    return values[:, pick], fits


def close_pairs(a: torch.Tensor, b: torch.Tensor, tolerance: float, chunk: int = 2048):
    """Nearest RMS distance from each row of a to b, and all pairs within tolerance.

    If a is b, a row is never matched with itself.
    """
    nearest, pairs, same = [], [], a is b
    for i in range(0, len(a), chunk):
        d = torch.cdist(a[i : i + chunk], b, compute_mode="donot_use_mm_for_euclid_dist") / a.shape[1] ** 0.5
        if same:
            rows = torch.arange(len(d), device=d.device)
            d[rows, rows + i] = torch.inf
        nearest.append(d.amin(1))
        hit = (d < tolerance).nonzero()
        hit[:, 0] += i
        pairs.append(hit)
    return torch.cat(nearest).cpu().numpy(), torch.cat(pairs).cpu().numpy()


def matches(a: torch.Tensor, b: torch.Tensor, tolerance: float, chunk: int = 2048):
    """Like close_pairs, but much faster: distances beyond the tolerance come back as inf.

    Two rows within an RMS distance t have means within t, so after sorting by
    mean only a narrow band of b has to be compared with each block of a.
    """
    same = a is b
    mean_a, order_a = a.double().mean(1).sort()
    mean_b, order_b = b.double().mean(1).sort()
    nearest = torch.full((len(a),), torch.inf, device=a.device)
    pairs, margin = [], 1.01 * tolerance
    for i in range(0, len(a), chunk):
        rows = order_a[i : i + chunk]
        low = torch.searchsorted(mean_b, mean_a[i] - margin)
        high = torch.searchsorted(mean_b, mean_a[min(i + chunk, len(a)) - 1] + margin)
        columns = order_b[low:high]
        if not len(columns):
            continue
        d = torch.cdist(a[rows], b[columns], compute_mode="donot_use_mm_for_euclid_dist") / a.shape[1] ** 0.5
        if same:
            d[rows[:, None] == columns[None]] = torch.inf
        d[d >= tolerance] = torch.inf
        nearest[rows] = d.amin(1).to(nearest.dtype)
        hit = d.isfinite().nonzero()
        pairs.append(torch.stack((rows[hit[:, 0]], columns[hit[:, 1]]), 1))
    pairs = torch.cat(pairs) if pairs else torch.empty((0, 2), dtype=torch.long)
    return nearest.cpu().numpy(), pairs.cpu().numpy()


def groups(pairs: np.ndarray, count: int) -> np.ndarray:
    """Label each item; items linked by any chain of pairs share a label."""
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])), shape=(count, count))
    return connected_components(graph, directed=False)[1]
