# Independent own encoder, seed29

Objective: new independently learned own representation instead of further
fine-tuning a validation-selected source. Train ConstructRegV2 construct_2m
1,884,227parameters from random seed29, on true MPRA train labels only. No
published network or teacher targets. The existing own Standard checkpoint
is read ONLY for two nonlearned reporter-flank buffers; no learned tensor is
copied. A unit test changes all supplied context learned weights and proves
identical fresh model parameters. Head biases use train means only.

Follow the successful own campaign's pure rawL1, active duplication, AdamW
WD.01, one-epoch warmup/cosine, EMA, max60epochs/min16/patience12. Deliberate
speed adaptations: BF16 and profiled batch128/256/512/768/1024, maximumLR6e-4
rather than old3e-4, EMA .999 per128actual presentations adjusted bybatch.
This is an independent new experiment, NOT strict seed-only confirmation.
Stop after declared patience without improvement in BOTH standalone and pair
selection; otherwise maximum60. Admit cost of full60 before fitting; don't
shorten it to fit a wallcap. All627661unique rows once each epoch plus one
extra exposure of each active row (maxlabel>=.5), expected932106presentations.
Report unique rows, repeated exposures, updates and realized epochs distinctly.

Profile training longest200bpinputs with6measured steps after3warmups; real
nonzero stem gradient, finite loss/clip, fastest under22GiB. Measure FP32
validation cost atbatch128. Full max60training+60validation costs x1.3+120s
must fit remaining cumulative cap10800seconds (3h), deducted from original
allocation. GPU0only, bothTF32off, no new allocation/reset. Non-admission is
an explicit outcome, not permission to truncate. Exact ReplayStream resume
model/EMA/bests/optimizer/RNG every100updates; deadline saves and fails rather
than claiming completion. Source max43/best31epochs previously took14169s in
FP32/batch128; this experiment measures acceleration, not assumes it.

Fixed own-only pair: .5existing2.053540Mcompact+.5fresh1.884227Mexpert,
total3.937767M (<4.107183Mbaseline),5forwardviews. No Malinois component. The
pair includes the compact model's disclosed historical transfer, so only
the new expert is clean random initialization, not the entire pair. Match
all validation sequence IDs/targets before combining. Pair alpha fixed; no
coefficient search. Cached compact predictions are validation-only, never
gradient targets. Standalone bestEMA by validationMAE; pair expert snapshot
chosen by pairMAE among quality-qualified snapshots if any, otherwise raw
best pair kept clearly NO_GO. Never label unqualified selection a victory.

Pair gates relative to current own Standard validation: MAEgain>=.25%,
RMSEgain>=.5%, eachcell/weak/moderate/strongMAE regression<=.5%. Selection and
patience on reused development validation are adaptive, not independent
release evidence. No test input/parsing/inference during this stage; no
publication. Published model files may be hashed by ancestral provenance,
never instantiated or used as parameter/target inputs.

Export complete standalone expert and selected pair-expert separately with
identity/context hash/random-initialization metadata, strict SHA runtime and
self-contained reporter data. Verify native reload parity on real mixed-
length DNA. Preserve every prior model and failed run. No additional model
or seed sweep is automatically authorized by this experiment.
