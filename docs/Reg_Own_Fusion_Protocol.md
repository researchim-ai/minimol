# Own cross-feature fusion: measured labels, no foreign model component

User corrects the product objective: own models. The7.81M mixture including
Malinois is an archived comparison, not the primary deliverable or our own
independent model victory. Preserve its immutable evidence, change current
post direction in a new draft. Keep2.05Mcompact and3.70Mown checkpoints.

One new architecture: both own frozen encoders feed a learned cross-feature
module, replacing fixed averaging with bounded zero-initialized residual.
Construct projection384 averaged over whole-construct RC views; expanded
summary144. LayerNorm+separate32dim projections, concatenated u/v/u*v/abs(u-v)
and two own point outputs+their difference. Head64/SiLU/dropout.1/3outputs.
Correction .25*tanh; exact zero-effect initialization. Total3,730,712weights,
under published baseline4,107,183,3forwardviews. No Malinois model or its
predictions are used in fitting or inference. Gene-regulation dataset name
'malinois' denotes the public data source, not a model dependency.

Own checkpoints retain earlier training/transfer provenance, including prior
external feature transfer. This is NOT a clean from-scratch claim. Full
self-contained export includes both own encoders and head; external teacher,
component weights and reporter-constant files are not needed at inference.
Ancestry receipt SHA verification may hash old foreign artifacts; do not
instantiate published networks or parse their predictions in this worker.

Train on ALL627661measured train rows,20cached passes,seed11,AdamW LR3e-4
cosine/WD.01,clip1. Objective measuredL1+.25MSE+.05residual_energy. No targets
from Malinois or7.81Mmixture; no assay labels outside train in gradients.
Frozen feature caches remain GPU RAM only (~1.45GB train+validation), no raw
DNA/features persisted. Both encoders remain eval/frozen; heads train with
dropout. Native padding/600bp reporter/whole-construct RC behavior retained.

Profilehead4096/8192/16384 using disposable head copies; choose fastest under
20GiB and admitting the ENTIRE20passes+60sexport/evaluationreserve with1.35
margin. Extraction preflight memory and deadline checks; totalstagecap600s
from remaining original allocation, GPU0 only, no reset or automatic sweep.
Stage interruption is not completion; no unlabelled shortening of epochs.

Validation evaluations predeclared0/5/10/15/20; pick lowest MAE only among
candidates passing ALLsource-relative gates: MAE gain>=0.25%,RMSEgain>=0.5%,
allcell+weak/moderate/strongMAE regression<=0.5%. If nonepass: NO_GO, no source
replacement, don't call epoch0 a trained improvement. Export actual failed
final model for traceability. All validation evidence remains adaptive.

Require zero-residual baseline parity, cache/native mixed-length parity
before+afterfit, frozen base state byte unchanged, head parameter updates,
self-contained full export/reload parity. Old source and primary manifests
unchanged. Published baseline is for external evaluation only, not training.
No new public-test access during this experiment; no publication.
