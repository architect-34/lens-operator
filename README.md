# lens-operator

**How accurately can a neural operator learn strong gravitational lensing, where does it fail, and are its errors small enough for fitting lenses?**

In strong lensing, a massive foreground galaxy bends the light of a galaxy behind it into arcs and rings. Given a map of the foreground mass and a picture of the background galaxy, a ray tracer calculates the lensed image exactly. This project trains a Fourier Neural Operator (FNO) and a U-Net of similar size to copy that calculation, then measures how far they can be trusted.

This is a study of accuracy and reliability, not a faster simulator.

## Main findings

1. **The U-Net is more accurate than the FNO.** On 3,000 held-out test pairs the mean image error is 18.4% for the U-Net and 23.5% for the FNO.
2. **Both do worst where it matters most:** on thin arcs, large lenses and lenses that are not centred in the image.
3. **Neither is accurate enough to replace the ray tracer in a fit at this noise level.** The Einstein radius usually comes out within about 0.3%, but that is 4 to 10 times the fit's own error bar.
4. **Neither is faster.** On the same GPU, the tuned ray tracer beats both networks at every batch size and precision tested.

![Example test images and where the networks go wrong](results/test_results.png)

## Results

Image error is the size of the difference from the exact image divided by the size of the exact image (relative L2). Values are means over three training seeds, and ± is the standard deviation between seeds.

| | U-Net | FNO |
|---|---|---|
| Parameters | 7.77 million | 7.96 million |
| Validation error | 11.7 ± 0.3% | 14.3 ± 2.4% |
| **Test error** | **18.4 ± 0.4%** | **23.5 ± 4.9%** |
| Test error, thick arcs | 15.7% | 20.1% |
| Test error, thin arcs | 25.7% | 31.6% |
| Test error, Einstein radius above 2.2″ | 27.0% | 35.6% |

One FNO seed trained much worse than the other two. The cause is unknown, and it is included in every average.

**Why test errors are higher than validation errors.** Swapping one ingredient at a time shows that the test mass maps cause the gap, not the galaxies. The test lenses sit further from the centre of the map than the training lenses. Moving identical lenses and galaxies together by 0.75″ raises the error from 10.7% to 40.1% for the U-Net and from 12.6% to 52.8% for the FNO, although the exact image only shifts.

**Small clumps of mass.** Both networks respond to small clumps, but too weakly. For a clump of 10⁹ solar masses the typical response is 78% of the correct strength for the U-Net and 72% for the FNO. The network's own error is larger than the clump's effect in about 9 out of 10 lenses.

**Basic physics.** Doubling the brightness of the galaxy should double the brightness of the image. The networks miss this by about 22% (U-Net) and 26% (FNO), because every training galaxy has the same peak brightness.

### Fitting test

300 simulated elliptical lenses with realistic noise, fitted for Einstein radius and two ellipticity numbers. The same fitting code, noise and starting points were used for every model. Ranges cover the three training seeds.

| | Exact ray tracer | U-Net | FNO |
|---|---|---|---|
| Average Einstein radius error | −0.00001″ | −0.0046″ to −0.0010″ | −0.0008″ to +0.0015″ |
| Typical Einstein radius error | 0.015% | 0.15 to 0.29% | 0.12 to 0.22% |
| Shift caused by the network, in error bars | – | 5.5 to 9.9 | 4.3 to 7.6 |
| Lenses with all three numbers within 3 error bars | 297 of 300 | 9 to 31 | 8 to 46 |

A good match to the image does not guarantee a correct answer: of the network fits that match acceptably, only 9 to 53% are right within their error bars.

### Speed

![Speed against accuracy](results/speed.png)

Milliseconds per image on an NVIDIA RTX 5050 Laptop GPU, and mean error on the same 500 test pairs.

| | One at a time | Batches of 32 | Batches of 128 | Error |
|---|---|---|---|---|
| Exact, 16 rays per pixel | 1.47 | 0.46 | 0.45 | reference |
| Exact, 4 rays per pixel | 0.53 | 0.12 | 0.14 | 0.3% |
| Exact, 1 ray per pixel | 0.30 | 0.02 | 0.03 | 1.6% |
| U-Net, 16-bit | 3.65 | 0.90 | 0.86 | 18.2% |
| FNO, 16-bit | 3.35 | 1.69 | 1.70 | 23.1% |

Ray tracing through a single lens plane is already cheap, so a network has little time to save here.

## Limitations

- **No real observations are used.** The mass maps come from a simulation, the background galaxies are processed Hubble images, and the lensed images are simulated.
- The fitting test is easier than a real fit: the galaxy, lens centre, blur and noise level are all known, and there is no external shear.
- There is one lens plane, one image size (128 × 128 pixels) and one blur.
- Each network was trained at one size for 20 epochs. A larger network, more training or shifted training lenses might do better.
- Clump masses assume a lens at redshift 0.5 and a galaxy at redshift 2.0.
- Speed was measured on one laptop GPU, without compiling any of the models and without gradients.

The test definitions are in [docs/metrics.md](docs/metrics.md). Most were fixed before the runs they judge. Anything added or corrected after seeing results is marked there. One example: the first "32-bit" network results were not fully 32-bit, so they were run again. The originals are kept in `results/tf32/`.

## Data

Two training files and one test file from Zenodo, about 9.4 GB in total. With the prepared images, allow about 18 GB of disk space. The published training files contain all 3,000 test galaxies and 1,923 of the 3,000 test mass maps, up to shifts, turns and scale. These were removed before training, together with their copies. The test file was never used to train the networks or choose their settings.

After removal there were 35,736 training pairs and 4,076 validation pairs, and no known copy of a mass map or galaxy appears in both. The ray tracer matches the published test images to within their noise: the median chi-squared per pixel is 1.00 over 2,936 images.

## How to reproduce

The results were made with Python 3.12, PyTorch 2.16 and an 8 GB NVIDIA GPU on Linux (WSL2).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest
```

Get the data and prepare the training images:

```bash
python scripts/download_data.py test_sets kappa_train sources_train
python scripts/convert_to_memmap.py
python scripts/training_radii.py
python scripts/make_split.py
python scripts/generate_images.py
```

Train both networks. Each run takes about 25 minutes for the U-Net and 60 for the FNO, and continues where it stopped if you run the same command again:

```bash
for seed in 0 1 2; do
  python scripts/train_full.py unet 20 $seed
  python scripts/train_full.py fno 20 $seed
done
```

Measure them:

```bash
python scripts/compare_full.py 20 0 1 2          # validation error
python scripts/evaluate_test.py 20 0 1 2         # test error
python scripts/plot_test_results.py              # first figure
python scripts/diagnose_test_gap.py 20 0 1 2     # why test errors are higher
python scripts/off_centre_test.py 20 0 1 2       # moved lenses
python scripts/physics_checks.py 20 0 1 2        # brightness and rotation
python scripts/unfamiliar_lenses.py 20 0 1 2     # lenses unlike the training set
python scripts/clumps.py 32 20 0 1 2             # small clumps

python scripts/fit_lenses.py exact 0             # fitting test
for seed in 0 1 2; do
  python scripts/fit_lenses.py unet 0 20 $seed
  python scripts/fit_lenses.py fno 0 20 $seed
done
python scripts/compare_fits.py 20 0 1 2

python scripts/speed.py 20 1                     # speed, with nothing else on the GPU
python scripts/speed.py 20 2
python scripts/compare_speed.py
```

Every number above comes from a file in `results/`. The trained networks are not in the repository because of their size.

## Layout

| Folder | Contents |
|---|---|
| `src/lens_operator/` | ray tracer, networks, training, metrics and lens fitting |
| `scripts/` | one script per experiment |
| `configs/` | settings for each experiment |
| `results/` | saved numbers and figures |
| `docs/metrics.md` | what is measured and how it is judged |
| `tests/` | automated tests |

## Future work

- Train with lenses shifted off centre, which targets the largest weakness found here.
- Train at one resolution and test at another.
- Try a DeepONet, and add uncertainty estimates.
- Lenses at several distances, where the exact calculation costs more and a network may have more to offer.

## Credits

- **Data:** A. Adam, L. Perreault-Levasseur and Y. Hezaveh, *Pixelated Reconstruction of Gravitational Lenses using Recurrent Inference Machine*, [Zenodo 6555463](https://doi.org/10.5281/zenodo.6555463), CC BY 4.0. Paper: [arXiv:2207.01073](https://arxiv.org/abs/2207.01073). The mass maps come from the IllustrisTNG simulation and the galaxies from the COSMOS survey.
- **Fourier Neural Operator:** Z. Li et al., [arXiv:2010.08895](https://arxiv.org/abs/2010.08895).
- **U-Net:** O. Ronneberger, P. Fischer and T. Brox, [arXiv:1505.04597](https://arxiv.org/abs/1505.04597).
