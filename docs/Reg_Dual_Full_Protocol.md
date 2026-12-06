# Full-data two-encoder distillation

User authorizes further strong improvement and keeping the mixture. Preserve
all frozen previous runs. Source EncoderMix20 remains2,053,540params. Teacher
is fixed50/50 own3.704M plus published Malinois4.107M, total7,810,916params,
5views. Malinois-derived lineage is explicit. LOCAL_USE only, no publication.

This changes data coverage and gradient scope from the failed subset recipes:
all627,661 train rows, both encoder convolution prefixes trainable. Targets
remain the same fixed mixture in rawlog2FC, no label-conditioned gating,
alpha/rank/LR sweep or true-assay labels in gradients. All model parameters
trainable; eval mode preserves inference RC averaging, disables dropout and
keeps remaining normalization behavior stable. No frozen-feature reuse.

Fixed final checkpoint after2 complete train epochs, seed11, AdamW LR1e-5,
WD0,50-step linear warmup and cosine to0, gradientclip1. BF16 forward/backward,
FP32 parameters and FP32 evaluation; cuDNN/matmulTF32 disabled. No EMA or
checkpoint selection on training probe/validation. Epoch0 is preserved as
fallback if quality gates fail. Never label train in-sample loss held-out.

Profile complete steps128/256/512 and teacher inference256/512/1024,5 measured
repetitions after2warmups. Use longest200bp train inputs for worst-case memory;
require finite loss/gradient and nonzero gradients in BOTH convolution stems.
Choose fastest under22GiB peak, predeclare cap1800s from original allocation.
Admit only when full target generation + full2epochs +120sreserve with1.35
margin fit remaining wallcap. Length-grouped sampler retains every row;
admission conservatively allows an extra partial batch per epoch. No horizon
shortening or silently dropping variable-length inserts.

Teacher targets cache only Nx3FP32 predictions (~7.53MB), source-row identity
pinned by cache manifest, no DNA/features copied. Resumable row-offset cursor,
identity and final SHA verification. Training uses exact ReplayStream resume,
optimizer and RNG every100steps/epoch. Resume retains same cumulative cap,
source/data/target recipe identity. Deadline stop saves state and fails the
job rather than pretending an incomplete experiment completed.

Fresh FP32 mixture and published-component validation predictions record
reproducible quality of the saved runtime. After full2epochs, student is
inferred once on full58,811 validation. Same fixed gates: source MAE gain>=0.25%,
source RMSE gain>=0.5%, every cell/weak/moderate/strong MAE regression<=0.5%.
All metrics/paired locusCI95 are descriptive after adaptive validation history.
Retain all failures, no source replacement on NO_GO. Verify exported folded
checkpoint reload parity on variable-length train DNA; verify both stems
changed, flanks and parameter cap unchanged. No new test inference or parsing;
ancestral receipt hashing may include already-used benchmark artifacts.

Post draft must distinguish student public-test evidence, large-mixture
validation evidence, and current training outcome. No SOTA/universal superiority
claim; published Malinois is part of the mixture. Do not publish the post,
data or weights automatically. No automatic extra training after this run.
