# GatedReg: research decision, 18 November 2026

## What the evidence supports

We cannot establish a globally best architecture from literature. Choose the next
experiment using task similarity, our observed results, parameter budget and cost.
The target is three-assay 200bp MPRA activity/probability prediction at <=1M total
parameters, not general DNA language modelling.

1. Human MPRALegNet (Nature 2025) is directly relevant to MPRA and uses
EfficientNetV2-like convolutional blocks. Original LegNet uses channel attention
and convolutional feature mixing. This supports trying inexpensive adaptive
channel weighting, not assuming its yeast recipe transfers unchanged.
https://www.nature.com/articles/s41586-024-08430-9
https://pmc.ncbi.nlm.nih.gov/articles/PMC10400376/
2. DREAM/PrixFixe shows strong CNN/recurrent models and the importance of training
components. Our small GRU hybrid is not an exact reproduction of DREAM-RNN.
https://pmc.ncbi.nlm.nih.gov/articles/PMC12339383/
3. ConvNova (ICLR 2025) supports dilated and gated convolutions, with a dual-branch
architecture. Its reported histone/genome benchmarks are not our MPRA dataset.
Our channel gate is SE-style, not a reproduction of ConvNova's dual-branch gate.
https://proceedings.iclr.cc/paper_files/paper/2025/hash/5e0da5da69b71349ae0bd7ad716e4bc9-Abstract-Conference.html
4. Koo lab's author report on AlphaGenome-to-MPRA adaptation (February 2026,
updated August) extracts a pretrained convolutional encoder and finds positional
flattening/head design important. This is an author technical report, not proof
that an unpretrained 1M CNN can reproduce those results. Its pretrained encoder
cannot be counted as a free, zero-parameter component of our model.
https://genomicsxai.github.io/blogs/2026-002/
5. PARM and other recent research are covered in Million_Reg_Research_Plan.md.
PARM implementation has a restrictive evaluation license; no code or weights
are incorporated. No external implementation was copied for this experiment.

## What went wrong with the earlier inference

GrammarReg best uncalibrated inner-dev Brier is about .10343 at 19 completed
epochs, compared with .08579 reached by the prior canonical CNN within20 epochs.
These are intermediate best-checkpoint values, not calibrated final evaluations.
The hybrid simultaneously changed depth6->3, added pair pooling and GRU, changed
readout and introduced RC relative to the successful control. Thus the observed
loss cannot be causally attributed to recurrence alone. RC invariance may also
be inappropriate for some directional promoter contexts; this is a hypothesis,
not a diagnosis. No matched RC experiment completed to resolve it.

## Implemented choice

GatedReg: **915375 total parameters**, including all heads. Six full-resolution
residual CNN blocks, width144, dilations1/2/4/8/16/32; four positional bins and
separate activity/scale heads as in our successful positional family. After each
block: masked channel average ->144-to18 bottleneck ->144 channel gains.
Gains equal2*sigmoid(logit); zero-initialized final projection makes every gate
exactly identity initially. Feature interactions can be learned without initial
suppression. No early downsampling, recurrence, transformer or external teacher.
The channel averages exclude padding. Canonical training/inference for this first
run, no RC augmentation, so it is closer to the successful canonical CNN recipe.
This is a task-specific combination of established components, not a claim that
channel attention is new. Width decreases to stay under the strict size cap.

Training keeps Huber+Brier, AdamW3e-4/cosine, batch128, seed11 and existing
train/dev/calibration groups. Do not change objective simultaneously. A separate
L1+assay-KL or MSE objective test is justified only after assessing this run.
Matched width144 ungated ablation would be needed to attribute a gain to gates;
it is not a prerequisite blocking this architecture experiment.

## Execution and decision

Stop the underperforming GrammarReg run, preserve its checkpoints and partial
history, mark it interrupted by research decision rather than completed. Carry
its full elapsed time into the original R2 budget. Start GatedReg on GPU0 with
two real-data profile epochs followed automatically by fresh60epoch/patience12
training if the existing speed/memory/cost gates pass. Active stage:
`artifacts/reg_gated_gpu0_v1`. Profile and main run use distinct checkpoints and
schedules. Profile is not a final quality estimate.

Report intermediate progress at comparable epochs. No automatic quality-stop at
20 has been implemented: the actual plan is60epochs max/patience12. If still far
behind at20, explicitly decide and record termination instead of suggesting a
stop rule exists when it does not. Do not tune on the opened chromosome test or
specialist author-validation set. Final raw MAE, calibrated Brier and per-assay
results precede any claim; multiple seeds and fresh evaluation are required for
a robust release claim. A new architecture alone does not guarantee closing the
~14% MAE gap to Malinois on the previous specialist comparison.


## Automatic completion analysis

`scripts/follow_reg_gated_report.py` waits for the current frozen producer, then
runs `scripts/report_reg_gated.py` on CPU with a 300-second cap deducted from
remaining stage allowance. It does not launch extra GPU experiments. Sources are
snapshotted; failed producers, modified sources and insufficient remaining budget
prevent reporting. `comparison_status.json` and `comparison.json` live in the
stage directory. The report verifies producer receipts, checkpoint hashes,
sequence/locus alignment, targets/masks and threshold protocol. Comparators are
completed seed11 positional1.089M/1.978M from reg_scaling_v1, not interrupted R2.
The 97.5% descriptive Brier intervals bootstrap locus groups; MAE is reported
per assay and macro averaged, without a fabricated MAE interval. Single-seed,
unequal-training-budget and development-selection limitations remain explicit.
Tests cover known paired deltas, identical-model intervals, mismatched objects,
thresholds, strict parameter cap, padding and actual short training.

## CellReg follow-up

Implemented CellReg943983parameters: retain GatedReg width144, four bins, heads,
loss, seed and canonical orientation. Share the first4blocks, then split features
into three streams. Each of the last2 shared convolution blocks is followed by an
independent rank16 pointwise residual adapter per assay. Initial adapters are
identity; parameter increase28608. This is inexpensive in parameters but repeats
last2block compute across assays, so real-data runtime admission is mandatory.
Tests verify initial equivalence with GatedReg (nonzero heads), cell isolation,
finite gradients and actual short training/checkpoint identity. It is not evidence
of a biological improvement. Active GatedReg remains unchanged.

`scripts/follow_reg_cell.py` waits for successful GatedReg completion, verifies
receipts/source hashes, deducts parent elapsed time and reserves300seconds for its
CPU report, then profiles CellReg before admitting60epochs/patience12. Original
budget is never reset. Output `artifacts/reg_cell_gpu0_v1`. Do not duplicate this
queue. Loss ablation and finer positional pooling remain subsequent experiments,
not silently bundled into CellReg. No new external test is opened.
