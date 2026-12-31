# How the test errors are defined

Fixed before any model was run on the 3,000 test pairs. The numbers are in
`configs/evaluation.json`. The arc cut-off and the thin-arc width were chosen
from true validation images only, without looking at any model's errors.

**Truth.** Clean images from the exact ray tracer (16 rays per pixel) with the
blur used in training, not the published noisy observations.

**Arc pixels.** Pixels where the true image is brighter than 10% of its own
peak. On validation images this is typically 6% of the pixels and 80% of the
light. The noise level is not used, because it varies about 30-fold between
the published sets and the cut-off would mean something different in each.
5% and 20% are also reported, to show whether conclusions depend on the choice.
"Arc" here means any lensed light above the cut-off, not only stretched arcs.

**Thin and thick arcs.** An arc pixel is thick if some 7 x 7 pixel square
(0.42 arcsec) of arc pixels contains it, and thin otherwise. Thin therefore
also includes the corners of broad images. Images need at least 20 pixels of
each kind to be counted.

**Errors for one image** (p = prediction, t = truth):
- relative L2: |p - t| / |t|
- arc, thin and thick error: the same, using only those pixels
- arc share: fraction of the squared error that falls on arc pixels
- flux error: (sum p - sum t) / sum t, with its sign
- frequency error: |P - T| / |T| in rings of spatial frequency 1 cycle/arcsec
  wide, from 0 to 8 (P and T are Fourier transforms)
- power ratio: |P|^2 / |T|^2 in the same rings; below 1 means lost detail

**Summaries.** Typical = median image, worst = 99th percentile. Spread between
training seeds and a 95% interval over halos are reported separately. The
interval resamples the 465 distinct halos, not the 3,000 images.

**Reported separately.** Images by Einstein radius (above 2.2 arcsec is rare in
training), and images that the training rules would have rejected because light
reaches the edge.

## Physics checks

Exact lensing obeys two rules, and nothing in either network enforces them.
Both are checked on 1,000 random test pairs, with the exact ray tracer put
through the same code as a control.
- Brightness: scaling the galaxy by 2 (or 0.5) must scale the image by the same
  factor. (Corrected after the run: this page first said that halving stays
  inside the training range. It does not. Every training and test galaxy peaks
  at exactly 1, see `results/source_peaks.json`, so both changes are new to the
  networks. The checks themselves are unchanged.)
- Rotation: turning the mass map and galaxy by 90, 180 or 270 degrees must turn
  the image. These turns are exact on the pixel grid.

Violation = |changed output - expected output| / |expected output|, where the
expected output is the model's own original output, scaled or turned. The error
against the exact image is reported beside it.

## Unfamiliar lenses

Settings are in `configs/unfamiliar_lenses.json`, fixed before the run. Truth
is always the exact ray tracer applied to the same finite 7.69 arcsec map.
- Large rings: the 1,298 pairs held out of training for having an Einstein
  radius above 2.2 arcsec. Reported separately for halos that training contains
  at a smaller size and halos that it does not contain.
- Analytic lenses: 1,500 smooth elliptical isothermal lenses with random size,
  axis ratio and angle, centred, without clumps or outside mass. They are drawn
  as pixel averages on the finite map, so mass beyond the map is missing for
  the truth and the networks alike.
- Reference: 1,000 validation pairs. All three sets use validation galaxies, so
  only the mass maps differ. Images that the training rules would reject
  (light at the edge) are left out of all three.

## Off-centre lenses (added after seeing the test results)

`scripts/compare_mass_maps.py` and `scripts/off_centre_test.py` were written to
explain why test errors are higher than validation errors, so they are
follow-up checks and not planned tests. "Offset" is the distance from the map
centre to the pixel with the highest kappa. A few very large offsets mean that
a companion galaxy, not the main lens, has the highest pixel.

## Small clumps

Settings are in `configs/clumps.json`, fixed before the run.
- 300 smooth centred elliptical lenses with validation galaxies. Each is imaged
  without a clump and with one clump of each mass, at the same place.
- Place: a random pixel where the exact smooth image is brighter than half its
  peak. This is the favourable case, because clumps away from the light do less.
- Clump: a truncated isothermal profile, b/2 (1/r - 1/sqrt(r^2 + a^2)), with the
  usual tidal size a = sqrt(b x Einstein radius). Its total mass is pi b a.
- Solar masses assume a lens at redshift 0.5 and a galaxy at 2.0. The files do
  not give redshifts that we rely on, so masses scale with that assumption;
  the images do not depend on it.

With T0 and T1 the exact images without and with the clump, P0 and P1 the
network's images, and dT = T1 - T0, dP = P1 - P0:
- clump effect: |dT| / |T0|; network error: |P0 - T0| / |T0|. If the error is
  larger, comparing a network image directly with data cannot isolate the clump.
  Both are also given within 0.5 arcsec of the clump.
- response error: |dP - dT| / |dT|. This lets the network's fixed mistakes
  cancel. 1 is what a network that ignored the clump would score.
- response strength: (dP . dT) / (dT . dT). 1 is right, 0 is no response.
- effect in sigma: |dT| / noise, for the median noise of the published sets.
  This is an upper limit on detectability, since refitting the smooth lens can
  absorb part of the change.
- Precision (added after the first run): networks run at 16 bits elsewhere, as
  in training. Rounding then changes an image by about 1%, which barely affects
  accuracy but swamps the lightest clumps (`results/precision_check.json`). The
  32-bit clump results are the ones to use. The 16-bit ones are kept for
  comparison. The fitting test must use 32 bits for the same reason.

## Fitting test

Settings are in `configs/fitting.json`, fixed before the run.
- Mock data: 300 centred elliptical isothermal lenses, Einstein radius 1 to 2
  arcsec, axis ratio q from 0.5 to 1, drawn on the finite map, with validation
  galaxies. Images come from the exact ray tracer, plus Gaussian noise whose
  size is drawn from the published sets' noise levels.
- Fitted: Einstein radius and two ellipticity numbers, e1 = e cos 2f and
  e2 = e sin 2f, with e = (1 - q) / (1 + q) and f the angle of the long axis.
  Two numbers are used because the angle means nothing for a round lens.
- Known to the fit: the galaxy, the lens centre, the blur and the noise level.
  There is no external shear. All of this makes the test easier than a real fit.
- Truth, exact fit and network fit all use the same map-drawing function, so
  the mass missing outside the map is missing everywhere and causes no bias.
- Method: least squares (Levenberg-Marquardt). It tries 286 starting lenses (22
  radii, each round and with two ellipticities in six directions), fits from the
  three best and never sees the true values. Slopes are finite differences for
  every model, so no model gets special treatment.
- Change after the first run: the fit first started from round lenses only and
  failed the check below. 6 of 300 elongated lenses were trapped in wrong
  solutions with a visibly bad chi2. Elongated starts were added; the pass rules
  were not changed. A second set of 300 lenses (seed 1), not used to find the
  problem, checks the repaired fit.
- Pull = (fitted - true) / estimated uncertainty. If the exact fit works, pulls
  have mean 0 and spread 1.
- The exact fit must pass before any network fit is judged. For each of the
  three parameters: mean pull within 3 standard errors of 0, spread between
  0.85 and 1.15; and at least 99% of fits converged and at most 1% with any
  pull beyond 5.

How network fits are judged (fixed before running any):
- The same 300 lenses, noise and starting points as the exact fit (seed 0), for
  all three training seeds of both networks, in 32-bit precision.
- Bias = mean of (fitted - true), with its standard error over lenses. The
  median error is given too, because a few failed fits can dominate a mean.
- Negligible: bias and typical (median) absolute error both below half the
  fit's own error bar. Otherwise the network's errors, not the noise, limit the
  fit, and its error bars cannot be trusted.
- A fit has failed if the Einstein radius is off by more than 0.1 arcsec or
  either ellipticity number by more than 0.1.
- Reduced chi2 shows whether the failure is visible: about 1 is a good match.

Correction after the first network fits: "32-bit" network runs were not fully
32-bit. PyTorch rounds the inputs of GPU convolutions to about 3 digits (TF32)
by default, which made chi2 jump by up to 88 when the radius moved by 1e-7
arcsec, and only 35 to 48% of network fits converged. `full_precision` now turns
this off, and the clump test, the precision check and all network fits were run
again. The first results are kept in `results/tf32/`. The exact ray tracer does
not use these convolutions, so its images and fits are unaffected. The judging
rules above did not change.

Added at the same time, after seeing the first network fits:
- A fit looks acceptable if its reduced chi2 is no more than 3 expected standard
  deviations (sqrt(2 / 16381)) above 1. Among those, we count how many have all
  three parameters within 3 of their own error bars.
- `scripts/check_network_fits.py` fits 100 lenses again from the true lens, to
  tell network errors from optimiser errors.

Correction to the judging rule, made after seeing the results: requiring the
median absolute error to be below half an error bar was a mistake. Noise alone
gives about 0.67 error bars, so even the exact ray tracer fails. The error the
network adds is instead measured as the median absolute difference between the
network fit and the exact fit of the same noisy image, and that must be below
half an error bar. The bias rule is unchanged. The networks fail either version.

## Speed

Fixed before running `scripts/speed.py`:
- Same GPU for all, one program at a time, inputs already in GPU memory, no
  gradients, no torch.compile for anyone. The time is from (mass map, galaxy) to
  blurred image, and includes scaling the network's input.
- Batches of 1, 8, 32 and 128. Each case warms up for 0.5 s, then three blocks of
  at least 0.2 s are timed, waiting for the GPU to finish. All cases are repeated
  three times in different random orders. We give the median and full range in
  ms per image, and repeat everything in a second fresh process.
- Exact ray tracer: "plain" is the code used in the rest of the project. "Tuned"
  (`src/lens_operator/fast.py`) gives the same image but computes fixed kernels
  once, as a trained network also has its weights ready. It is timed with 16, 4
  and 1 rays per pixel. Its arithmetic is 32-bit, as the FFTs have no 16-bit mode.
- Networks: 16-bit as in training, 32-bit with PyTorch's default TF32 rounding,
  and full 32-bit. Speed uses training seed 0, as the seeds differ only in weights.
- Speed is given next to image error on the same 500 test pairs, against the
  16-ray exact image. Fewer rays are an approximation too, and are scored alike.
- A is called faster than B only if its median is at least 10% lower in both runs.
