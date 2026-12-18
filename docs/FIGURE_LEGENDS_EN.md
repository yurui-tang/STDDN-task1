# Figure legends

All numerical panels use the archived study measurements. Numbers following STDDN method labels give the history correction interval in frames. Deviation measures distance from the specified model reference. Error against observations is reported separately.

**1. Exposure to an atypical neighbour in GC 2040.** Position deviation for pedestrian slot 76 relative to full recomputation. The dashed vertical line marks frame 469. The high simulated velocity belongs to a model state. All three methods use the same 12-frame correction interval.

**2. End-to-end STDDN runtime.** Mean of the four scene-specific median times, with five processes per scene, one warm-up and two order-rotated measurements per process. Each process contributes its mean time. The synchronized wall time includes graph capture. All methods used FP32 on one RTX 3090.

**3. Trajectory fidelity by recording subset.** Bars show unweighted means over individual clips. The second group removes GC 2040 from the first. The combined set contains the initial 22 and 12 additional clips. Some clips share a recording. These overlapping groups do not constitute independent datasets.

**4. Spatial scaling at fixed density.** Timings include neighbour search in all full paths. Panels a and b show GC and UCY weights. At each population size, the median of seven CUDA event measurements was taken per process, then the median over three processes. The benchmark evaluates one pedestrian interaction frame, excluding the simulator loop and obstacle branch.

**5. Matched eight-frame correction.** a, Paired wall-time saving relative to first-order correction. Each point represents one process and each black segment marks the median of five paired percentages. b, Each point compares mean deviation in one of 34 clips. Points below the identity line favour full spatial evaluation.

**6. Transfer of current-neighbour evaluation.** a, SPDiff with direct neighbour indexing on an RTX 3090. b, TEC-RL with a compact set of valid attention inputs on a single Xeon Silver 4314 thread. Five process pairs per dataset with seeds 901–905. Each TEC-RL point combines two 100-step windows before taking the ratio. Horizontal segments mark median paired percentages. The report table uses ratios of median times. SPDiff uses locally trained multi300 weights, and TEC-RL uses the demonstration policy.

**7. Eight-frame history correction in SPDiff.** a, Incremental time saving relative to direct neighbour indexing with full history. Each point is one paired run and black lines mark the median. b, Mean trajectory deviation from the dense reference for each seed on a logarithmic scale. All five seeds 911–915 are shown. Large values indicate numerical instability. For UCY the reference itself diverged for seeds 912 and 914, while the history proxy also diverged for seeds 911 and 915 despite a stable reference.

## Earlier studies

**S1. Ten training updates.** The archived V6 sequence includes forward, backward and optimizer steps. Each batch contains two ten-frame clips. This early study evaluates heading and grid reuse separately from the subsequent inference work.

**S2. Refresh schedules.** Each point in the V6 study represents one schedule. Times are medians of measured runs. Displacement is measured against the full reference.

**S3. History correction under the original risk budget.** Changes after applying history correction at the same refresh times. The time ratio uses two process reruns. Negative values indicate reductions.

**S4. Reuse of layer messages.** The V10 scheme stores aggregated messages and history codes at frame r. The decoder receives the current node representation and corrected history at a later frame t. This diagram depicts the earlier cached variant.

**S5. Runtime and mean deviation.** Four scene panels show the V10 block cache and message cache over the evaluated refresh intervals. Each time is the median of three processes. The vertical axis is logarithmic.

**S6 and S7. Paired clip comparisons.** The reference refreshes whole blocks every four frames. S6 uses scene-specific intervals and S7 uses 12-frame node-response refresh. Left panels show mean deviation. Right panels show ratios of median times and the range of three paired ratios. Ten of the 14 clips are from GC.

**S8. Changes in neighbourhood membership.** a, Mean feature error over 316 interventions with equal neighbour counts. b, Mean trajectory deviation across four scenes with the original history network at every frame.

**S9. Spatial approximation and the cost of history encoding.** a, Spatial variants at full history resolution. b, Joint runtime and deviation for five configurations that use the history proxy. Values are equally weighted across four scenes.

## Artwork

Figures are supplied at 183 mm width with editable labels, vector PDF and SVG copies, and 600 dpi PNG exports. Layout references include the Nature research figure guide on [artwork specifications](https://research-figure-guide.nature.com/figures/preparing-figures-our-specifications/) and [panel layout](https://research-figure-guide.nature.com/figures/building-and-exporting-figure-panels/).
