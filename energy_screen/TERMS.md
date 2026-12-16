# Ultrasound reasons and ideas for terms

Workshop notes, 15 Dec 2026. Background reading: nobody needs this file to do the tasks. The group builds the first two terms below. The rest are ideas, not tested methods.

## Overview

**The current energy** (`solver/brackbill_saltzman_paper.py`):

    I = I_s + lambda_v * I_v + lambda_o * I_o
    I_s = integral of (x_xi^2 + x_eta^2 + y_xi^2 + y_eta^2) / J     smoothness
    I_v = integral of w * J^2                                         weighted cell area
    I_o = integral of (r_xi . r_eta)^2                                orthogonality (off, lambda_o = 0)

- **Production settings:** `lambda_v = 8.0`, 5,000 sweeps.
- **Where the randomness comes from:** a random weight map `w` made of signed Gaussian bumps.
- **Lesion protection:** applied after the solve, by scaling the displacement down around the detected lesion.

**Coordinates.** `x` is lateral, across the image (columns). `y` is depth, down the beam (rows). The probe sits at the top edge, `y = 0`.

## What real breast ultrasound does, and what a warp can get wrong

General ultrasound physics and the BI-RADS ultrasound lexicon, summarised. Each item names the warp property it constrains.

1. **The beam goes straight down.**
   - A linear probe fires parallel scan lines from the skin downward, so every image column is one scan line.
   - Acoustic artefacts run along these columns: posterior shadowing (typical of malignant masses), posterior enhancement (typical of cysts), and edge shadows at lesion margins.
   - A real image never has a shadow that leans, so a warp should keep columns near vertical.

2. **Speckle size belongs to the scanner, not the tissue.**
   - Speckle is an interference pattern. Its grain size is set by the beam: grains are finer along depth than across.
   - When real tissue moves, the speckle pattern changes, but the grain size does not.
   - A warp that stretches a region by 30% also stretches its speckle by 30%, which no scanner produces.
   - So local stretch should stay bounded, mostly in homogeneous tissue.

3. **Real deformation comes from probe pressure.**
   - Free-hand scanning pushes down along the beam. Tissue compresses along depth and, being nearly incompressible, bulges sideways.
   - **Stiffness, small deformation** (Samani et al. 2007, 169 ex vivo samples, doi 10.1088/0031-9155/52/6/002): fat and fibroglandular tissue are similar; fibroadenomas are about 2 times stiffer; fibrocystic disease (benign) and malignant tumours 3 to 6 times, up to 13 times for high-grade invasive ductal carcinoma.
   - **Stiffness, large deformation** (Krouskop et al. 1998, doi 10.1177/016173469802000403): fat stays the same, while glandular tissue becomes about 10 times stiffer than fat.
   - **In the picture, the skin stays and deep tissue shifts most.** The image frame is fixed to the probe, so the skin stays at the top edge. The chest wall is rigid, but pressing brings it closer to the probe. Tirindelli et al. 2021 (arXiv 2105.02188) model it as zero shift at the probe, rising linearly to the full probe movement at the bone and below.
   - So realistic deformation is mostly along depth, zero at the skin, growing with depth, and smallest in strain inside tumours.
   - **Limit of this solver:** the bottom image edge is fixed, so it cannot reproduce the largest shift at the bottom edge.

4. **The anatomy is layered.**
   - From top to bottom: skin, subcutaneous fat, Cooper's ligaments (thin bright oblique lines), fibroglandular tissue, retromammary fat, pectoralis muscle.
   - Layers slide along each other at fascial planes. They do not cross or fold.
   - Bending a layer is plausible. Making it wavy at a scale finer than the bumps is not.

5. **The lesion's diagnostic features must survive.** These BI-RADS descriptors decide benign against malignant:
   - **Orientation:** "not parallel", or taller-than-wide, is a strong malignancy sign. A warp that squashes a tall lesion into a wide one changes the evidence for the label.
   - **Margin:** circumscribed against angular, microlobulated or spiculated. Local shear at the boundary can blur or sharpen it.
   - **Shape:** oval, round or irregular.
   - **Posterior features:** the shadow or enhancement column must stay attached to the lesion, directly below it.
   - **Surrounding tissue:** architectural distortion and straightened Cooper's ligaments around a mass are signs too. So the band around the lesion matters, not only the lesion itself.

6. **Brightness changes with depth.** Attenuation and the scanner's depth gain set an expected brightness per depth. Moving tissue far up or down puts its brightness at the wrong depth. This is a mild effect, but it argues for bounded vertical displacement.

## Candidate terms

Each term enters through a hook in `terms.py`: **weight** (change the weight map), **solver** (add a residual to the Euler equations) or **protection** (change the tumour blend mask).

### The group's two terms

**G1. Tumour term: warp around the tumour** (items 3, 5)
- **Why:** tumours are stiffer than normal breast tissue, so the soft tissue next to them gives way.
- **What:** a ring of changed weight around the tumour. The weight inside the tumour stays 1.
- **Check:** tumour overlap, height/width change, edge sharpness.
- **Caution:** the tissue around a tumour is evidence too (item 5, surrounding tissue).

**G2. Probe term: the sides droop** (items 1, 3)
- **Why:** a simple reading: the probe presses hardest under its middle, so the sides sit lower.
- **Energy:** `mu/2 * integral of (y - y_wanted)^2`. **Residual:** `Ry += mu * (y_wanted - y)`, `Ryy += -mu`. The left and right edge nodes slide to `y_wanted`.
- **Check:** scan-line tilt and height/width change.
- **Closest published model:** Tirindelli et al. 2021 move the tissue above a bone up towards the probe, linearly with depth, and leave the tissue beside the bone still. So the sides end up lower because the middle moves up, not because the sides move down. `CENTRE_UP` near 1 is closer to that paper than 0.
- **Caution:** this is a simple picture of pressing, not a tissue simulation. The bottom edge cannot move.

### Other weight-map terms

**W1. Laterally elongated bumps** (items 3, 4)
- **What:** draw anisotropic bumps, wider than tall, so the forcing follows horizontal layers.
- **Expected effect:** fewer column tilts, more layer-like motion.
- **Check:** column tilt, lateral share of displacement.

### Choosing among warps (no solver changes)

**S1. Diversity by best-of-K**
- **What:** for each new warp of an image, draw K candidate weight maps and keep the one whose warp differs most from that image's earlier warps.
- **Cheap version:** compare the weight maps instead of solving every candidate.
- **Expected effect:** more variety at the same strength.
- **Check:** within-image variety against baseline.

**S2. Plausibility filter**
- **What:** draw a warp, reject it if it breaks a rule, and redraw.
- **Rules:** column tilt above some degrees under the lesion, a taller-than-wide flip, or speckle stretch above some percent.
- **Why it's in the list:** cheap, transparent, and directly tied to items 1, 2 and 5.
- **Check:** how many draws are rejected, and the metric distributions after filtering.

### Solver terms (real math)

**E1. Column straightness** (items 1, 5)
- **Energy:** `lambda_c * integral of x_eta^2`. It penalises lateral position changing with depth along a grid column.
- **Residual:** `Rx += lambda_c * x_etaeta`, Newton diagonal `Rxx += -2 * lambda_c`.
- **Expected effect:** scan lines stay vertical, so shadows stay under the lesion.
- **Check:** posterior column tilt, at matched strength.

**E2. Depth-direction preference** (item 3)
- **Energy:** `lambda_l * integral of |grad(x - xi)|^2`. It penalises lateral displacement altogether.
- **Residual:** `Rx += lambda_l * (x_xixi + x_etaeta)`, `Rxx += -4 * lambda_l`.
- **Expected effect:** compression-like warps that move tissue mostly along depth.
- **Check:** lateral share of displacement, at matched strength.

**E3. Near-incompressibility** (item 3)
- **Energy:** `lambda_a * integral of (J - 1)^2`.
- **Note:** the integral of J is fixed by the boundary, so it drops out of the Euler equations. This term is therefore exactly the volume term with `w` raised by a constant, `w -> w + lambda_a / lambda_v`. It is a weight-map term in disguise.
- **What to show:** derive it, confirm it numerically, and explain why it lowers the strength.

**E4. Layer-aligned smoothness** (item 4; stretch goal)
- **What:** take the local layer direction from the image's structure tensor. Penalise bending of displacement across layers more than along them.
- **Status:** anisotropic, image-driven, and the hardest to make stable. 

**E5. Speckle-preserving stretch cap** (item 2)
- **What:** penalise cell stretch beyond a tolerance, for example `integral of max(0, |sigma_i - 1| - t)^2`, where `sigma_i` are the principal stretches.
- **Why it's hard:** the penalty is nonlinear, so the Newton diagonal must be derived with care.
- **Check:** speckle grain-size change.

### Protection terms

**P1. Peri-lesion halo** (item 5, surrounding tissue)
- **What:** widen or add a second ring to the protection mask, so the band around the lesion (architectural distortion, ligaments) also moves less.
- **Check:** lesion Dice and margin sharpness against strength lost.

**P2. Orientation lock** (item 5)
- **What:** inside the lesion, blend the displacement toward its best-fitting rigid motion (rotation plus translation) rather than toward zero.
- **Expected effect:** the lesion moves with the tissue but keeps its shape and orientation.
- **Check:** aspect-ratio change, taller-than-wide flips.

## One rule for every comparison: match the strength

- **The trap:** a term that only makes warps weaker will look safer on every lesion and artefact measure.
- **The rule:** before comparing, tune each term's own strength knob so the median displacement is within 10% of baseline on the screening set. `screen.py` reports `strength_ratio` for this.

## What the screening can and cannot say

**What it can say.** The screening measures the geometry and the image:
- folds;
- lesion shift and shape;
- column tilt;
- speckle stretch;
- variety;
- cost.

**What it cannot say.** None of these has been shown to predict classification performance. Treat the screening as a filter, not as evidence that a term helps.
