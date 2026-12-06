# Joint own encoders after a failed frozen-feature fusion

User objective is own models. Start from own3.703733M source, not failed
fusion weights, not7.81Mmixture or dual-distilled checkpoints. Build the
same zero-initialized own cross-feature architecture3.730712M. This time
both own convolution encoders really receive gradients. Replace legacy
ResidualReadout with same-state MeanOnlyReadout; remove feature no_grad
explicitly. Keep unused scale head frozen; count all weights conservatively.
Inherited prior transfer is disclosed, not a scratch claim.

Train FULL627661measured rows for2completeepochs, no foreign network or targets,
no frozen-featurecache. Loss L1+.25MSE, directly on rawthree-cell measurements.
Differential AdamW LR encoder3e-6/readout1e-5/fusion1e-4,cosine,WD.01,clip1,
seed11. EMA .999 per128presentations adjusted for actual batch size. Own base
remains eval for paired whole-reporter RC averaging and stable normalization;
head dropout.1 trains. Eval does not disable autograd. FP32 parameters/eval,
BF16forward/backward, cuDNN/matmulTF32off. Save exact replay every100updates.

Profile FULLforward/backward128/256/384/512,5measured after2warmups,finite
loss/clip and nonzero BOTHstem gradients. Fastest under22GiB; admit entire
2epochs plus150sevaluation/export reserve with1.35margin. Cap1800original
allocation, GPU0, no reset, no further sweep. If no admission: report no run,
never cut epochs. Deadline stop saves state and fails, not fake completion.

Source anchored by SHA and short native parity vs saved full validation.
EMA validation after epochs1/2, epoch0source as fallback; select lowest MAE
only among candidates passing all original source-relative gates: MAE gain
>=.25%,RMSEgain>=.5%,allcell/strataMAE regressions<=.5%. If none qualify, export
failed final EMA with explicit role, not epoch0 as new quality improvement.
Full coverage asserted, actual encoder weight changes/buffer invariance and
self-contained reload parity checked. New unit proves real stem gradients,
initial/source parity and reload without source/flank artifacts. No test or
publication, no Malinois model loaded. Ancestry byte hashing may include old
foreign comparison files but training does not instantiate/read their models
or predictions. Validation remains adaptive research evidence.
