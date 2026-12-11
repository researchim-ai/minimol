# Minimol release preview: prepared assets and remaining gates

7 December 2026. The release story is a usable molecular/biological research lab
with compact specialists, explicit data locations, own-CSV learning and reproducible
experiments. Technical readiness has progressed; broad scientific superiority has
not been established. This candidate is prepared locally, not publicly hosted.

## What is prepared

The checked local candidate directory is `artifacts/release_candidate_v1/preview`.
Its `release.json` lists exact filenames, byte sizes, SHA256 hashes, artifact roles
and recorded licenses. `SHA256SUMS` also pins the release manifest. Separate assets:

- Git-free source code, English/Russian README, dataset locations and guides.
- Current runtime wheel and an exact-version CPU dependency list.
- Nine-profile Solv/BBB/GB1/RNA kit, including its source-specific model notices.
- Six-endpoint CYP single/ensemble weights and their own notices.
- Attributed six-endpoint CYP reproduction data, with consumed public benchmark
  labels/predictions clearly separated from scientific confirmation.
- Full native CPU performance report and a standard-library verification script.

The data asset is not all 54 catalog entries, nor packaged RNA/GB1 training data.
Other dataset links and local paths remain in DATASETS.md. Code, data and tensors
retain their recorded terms; the dataset is not relabeled Apache-2.0.

## Bootstrap without importing the project

From the release directory:

```bash
python verify_release_v1.py .
python verify_release_v1.py . --unpack --out ../minimol-unpacked
```

Verification/unpacking needs only Python's standard library. The checker verifies
all asset hashes and archive paths; links, traversal, duplicate members and source
Git/local-state payloads are refused. Existing destinations are preserved. Output
must be separate from the release directory. SHA256 is a consistency check, not a
publisher signature; compare the manifest hash to a separately trusted value when
it is eventually published.

`INSTALL.md` in the release directory gives the environment and demo commands.
Unpacking is offline; installing dependencies still needs a package index unless
a wheelhouse is supplied. The kit's embedded older wheel is retained as historical
payload. Use the current top-level wheel for lab/data/demo/benchmark commands.

## Evidence available today

- Native inference: 21 modes passed the isolated installed-package demo.
- CSV lab: both real-data integration tasks passed, including a separate installed
  replay and fresh binary reproduction with source-data access blocked.
- CPU resources: 21 fresh profile workers, two batch sizes, ten measurements each;
  [methodology and scope](CPU_Performance_v1.md).
- Original model weights and all scientific test results are preserved. No new
  biological test evaluation or parameter search was performed for this package.
- Source exports are separate from the original history, which remains unsuitable
  for a clean direct publication because of historical local-state payloads.

## What a convincing public release still needs

1. A clear flagship claim with independent measured-cohort confirmation. Existing
   RNA N50 gain is same-study, N25 is a tie, and CYP has no adjusted positive gains.
2. A public location for the exact prepared data/model assets and a tested download
   path. No URL is invented and no upload is performed by preparing this candidate.
3. External-user install → predict → own-CSV train feedback. Local checks do not
   stand in for acceptance by people outside the project.
4. A frozen end-to-end agent benchmark with real scored research artifacts.
5. Another deployment platform and production workload validation if making broader
   installation, latency or memory claims.

The release text can state measured resource use, exact model sizes and scoped
benchmark results. It cannot yet state universal biological competence or broad
superiority over large models. The source/data conditions are already in the
records; no separate interactive license-review step is imposed on the user.
