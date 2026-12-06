# Sample2019 designed library: bounded local zero-shot evaluation

Reviewed 2026-12-02. Decision **LOCAL_USE for this explicit evaluation only**.
No redistribution of data, annotations, author code or weights is approved.
The generic adapter remains `metadata_only` to prevent generic training assembly.
This review follows the historical metadata-only review; it does not rewrite it.

Primary sources:
- [GSM3130443](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3130443)
- [GEO payload](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM3130nnn/GSM3130443/suppl/GSM3130443_designed_library.csv.gz)
- [Study methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/)
- [GEO terms](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html)
- [Author annotation usage](https://github.com/pjsample/human_5utr_modeling/blob/d53df410c7fb3fcd4bc4541bd7e8c6dc52b66fbe/human_5utrs/human_utr_modeling.ipynb)

GEO public data terms retain submitter rights. No specific additional restriction
was identified in the sample/series metadata. This supports bounded local research;
it does not establish a CC0/Apache license or commercial/model-release clearance.
Downloaded payload and read-only notebook remain in ignored caches. Notebook is
GPL-3.0 repository material: parsed as JSON for annotation facts, never executed,
imported, copied into application code or redistributed. No author model weights
were acquired. The independent adapter uses the GEO table's own annotations.

Compressed CSV: 17,332,142 bytes, SHA256
`b72ac298cb0f4d21f911d330c0def06f8d94f15d9f8cc22f3a50ae87a7ef7ee5`.
100,017 rows, 50nt directional ACGT insert. `total` equals sum of raw fraction
counts 0..13; `r_total` is normalized mass and is not read depth. `rl` is processed
experimental MRL, in ribosomes per mRNA. `library`, `designed`, `mother`, `info1`
and `info2` explicitly identify human UTR membership and ENSG/ENST annotation.
SNV normal/variant are `info4`; `mother` is the reference even for intentional
variants (designed=True). Point variants must differ by exactly one nucleotide.
Indel/del must not be relabeled SNV.

Notebook SHA256 `6cbb9d2eb2adbe272b3b475304371e507c8005a9663c1e617ea92517ca3e02f4`;
Git blob SHA1 `fe6e053392690e0f85fc6bf70223980a97fb477d`. It corroborates `library`
semantics. Its target-fitted scaler, top25k pool and retrained model are NOT our
protocol. Published human comparison used a model additionally trained on some
designed sequences; our six models have not received that training. No claim of
matching published benchmark IDs, training recipe or original Optimus weights.

GEO identifies HEK293T and eGFP. Study methods identify 25nt defined upstream
leader and the eGFP CDS; these are context, not appended model inputs. Unmodified
uridine for this designed sample is inferred from study IVT methods/default
context, not an explicit sample chemistry tag or chemical measurement. Preserve
that limitation. This is a new library from the same study, not independent-lab
validation or endogenous whole-transcript prediction.

Six model report hashes were sealed in acquisition_lock.json before downloading
and reading target rows. Schema/annotations were then inspected before ANY model
outputs; target labels are now available for QC but never used for fit, calibration,
seed selection or cohort optimization. Final protocol is sealed before scoring:
minimum100 raw reads, finite MRL without range clipping; primary exact-designed
human UTRs with authentic ENSG/ENST; separate exact-designed SNV/reference and
individual engineered sublibraries. Synthesis errors/control origins/unmapped
records not pooled into primary. No arbitrary sequence-based cohort assignment.

Exclude exact/Hamming1 neighbors to ALL previously observed raw replicate1+2
sequences, including heldout input identities, and exclude mapped target genes
or design families when any annotated member/mother has such a hit. Source
labels are never opened. This is not a homology/indel firewall or proof of
source gene-heldout testing, since random sources lack gene labels. Human
bootstrap resamples authentic ENSG groups. SNVs are grouped by the authentic reference `mother`, not suffixed variant IDs.
SNV reference families are not universal gene IDs; cross-cohort gene-family independence is not asserted. Paired SNV-effect
scoring is deferred until one-to-one reference/alternate mapping is audited.

No tuning on this benchmark after scoring. Future adaptation must use a separate
training partition/task version and fresh heldout families; keep this result.
