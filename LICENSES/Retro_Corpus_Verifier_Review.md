# RetroEnv corpus-verifier and TRAIN-witness review

Data:LiteFold/RetroEnv-Curated revision59e54ce336297dca637e0d69b6b71eddd1c6c820,
CC-BY-4.0,source attribution LICENSES/RetroEnv_Attribution.md.
New narrow acquisition:library/reactions.jsonl.gz,frozenstock,and
ONLY tasks-private/train.jsonl for offline supervision/verifier acceptance.
Private validation/test/heldout answers and all-template library are NOT acquired.
The earlier public-input-only config remains unchanged;this is a separately
versioned TRAIN-only scope under the user's instruction to implement remaining research.

Official environment reference,read only as text for semantics/license review:
https://github.com/adithya-s-k/FineEnvs/tree/fee6f71a70d0df315c2e2712859eb15689968b3a/09-retroenv
Root LICENSE declares Apache-2.0. No upstream environment code is executed or
vendored by this implementation. Our verifier is a deliberately narrower
corpus-supported,achiral,exact-reactant route checker. It is not the full upstream
template/reagent-augmented/stereochemical verifier and cannot claim its benchmark scores.

The full corpus is verifier evidence,not a public search index. Expose only
visible=true rows to candidate search; TRAIN tasks additionally need own-route,
patent/scaffold/near-duplicate hiding before any train-time search. Until that
adapter and visible-template proposal path are verified, search/training_ready
remain false. Public tasks do not carry hidden reference routes/difficulty.

Offline TRAIN witness acceptance is not heldout solving or chemical laboratory
validation. Unsupported routes remain unknown/rejected by this limited checker,
not proof that chemistry is impossible. No synthesis instructions/public model
or raw data release is performed;all payloads remain ignored LOCAL_USE caches.
