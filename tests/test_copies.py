import torch

from lens_operator.copies import close_pairs, fingerprint, groups, matches


def test_finds_shifted_turned_and_rescaled_copies():
    generator = torch.Generator().manual_seed(0)
    big = torch.rand(5, 80, 80, generator=generator)
    big[:, 38, 41] = 5  # an unambiguous peak
    crop = lambda m, dy, dx: m[8 + dy : 72 + dy, 8 + dx : 72 + dx]
    maps = [crop(m, 0, 0) for m in big] + [3.7 * torch.rot90(crop(big[2], 5, -7), 3), 0.2 * crop(big[4], -6, 2)]
    prints, fits = fingerprint(torch.stack(maps), half=10)
    assert fits.all()
    nearest, pairs = close_pairs(prints, prints, 1e-5)
    label = groups(pairs, 7)
    assert label[2] == label[5] and label[4] == label[6]
    assert len(set(label.tolist())) == 5
    assert nearest[0] > 1e-3


def test_fast_matching_agrees_with_full_search():
    generator = torch.Generator().manual_seed(1)
    a = torch.rand(300, 16, generator=generator)
    b = torch.cat((a[::3] + 1e-4 * torch.randn(100, 16, generator=generator), torch.rand(200, 16, generator=generator)))
    for x, y, expected in ((a, b, 100), (b, b, 0), (*(torch.cat((b, b[:50])),) * 2, 100)):
        near_full, full = close_pairs(x, y, 1e-3, chunk=64)
        near_fast, fast = matches(x, y, 1e-3, chunk=64)
        assert len(full) == expected
        assert set(map(tuple, full)) == set(map(tuple, fast))
        found = near_full < 1e-3
        assert (found == (near_fast < 1e-3)).all() and (near_full[found] == near_fast[found]).all()
