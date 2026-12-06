# Sample2019 variable-length RNA: local data preparation review

Reviewed 2026-12-02. **LOCAL_USE, explicit task adapter only.** No approval for
redistribution, commercial use or model release. Generic training assembly stays
blocked until a supported variable-length task/trainer contract exists.

Primary sources:
- [GSM4084997](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4084997)
- [Processed experimental data](https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4084nnn/GSM4084997/suppl/GSM4084997_varying_length_25to100.csv.gz)
- [Sample2019 methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/)
- [GEO terms](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html)
- [Pinned author notebook](https://github.com/pjsample/human_5utr_modeling/blob/d53df410c7fb3fcd4bc4541bd7e8c6dc52b66fbe/modeling/Varying_length_25to100_modeling.ipynb)

GEO public data terms retain submitter rights. No specific additional restriction
was identified in sample/series metadata. Use is limited here to local research;
GEO availability does not establish a CC0/Apache license. Article rights are not
automatically a separate license for GEO data. No author model weights acquired.

Payload15,437,518bytes,SHA256
`067dafb970278953cad66c5e5caa0cd97e235cef04f5aff36b2d32bfffa1e36c`.
106,530rows,25–100nt directional ACGT; declared `len` equals actual length.
`total_reads` equals the sum of raw fraction counts0..12, while `total` is
normalized mass. `rl` is processed experimental MRL (ribosomes per mRNA).
Actual table and notebook establish variable length. The SOFT field containing
cutadapt59 is not used as a table-length/parser specification.

`set` is explicit source annotation:random87,000,human16,739,controls1,017,
with_uaugs900,no_uaugs874. The latter three occur only at50nt. Table has no
ENSG/ENST, reference-mother, gene or transcript mapping. Do not invent gene IDs
or infer human membership from sequence motifs. Human labels remain separate.

Sample metadata identifies HEK293T/eGFP. Study methods identify an upstream
fixed leader and the eGFP reporter context. Unmodified U is inferred from study
methods, not an explicit sample chemistry tag. Neither full transcript nor
independent-laboratory replication is measured by this dataset.

Notebook439,816bytes,SHA256
`14ad1a7d37464ce80eafeac0b1889d1aa2c0fb7855b4b71af0e5269d88b6c145`,
Git blob SHA1 `d803f050c74530c3f9add925c9d2484e7b6613a6`, at pinned commit above.
GPL-3.0 repository material was parsed only as JSON/source text for facts;
no execution/import, no notebook code vendored into the application. Notebook,
raw/processed tables and all run artifacts remain ignored. Its target-fitted
scaler and published test selection are not adopted in this independent task.

Prepared task QC is fixed before model outputs:≥100rawreads,finiteMRL,no range
clipping. This is intentionally a new grouped task, not the paper's official
split. Grouping and prior-input exclusion use the CDS-aligned last25nt:
connected components under exact/Hamming≤1, including all target rows before
QC; components adjacent to any prior435/436/443 input/mother anchor are excluded.
Use source sequence columns only, not their labels. Mixed random/nonrandom
components are quarantined from primary training, even if the nonrandom row
fails QC. Random groups are split80/10/10 by deterministic hash, not label/read
ranking. All retained human examples are separate transfer inputs.

This conservative sequence firewall also catches many different-length variants
sharing a proximal suffix. It does NOT prove absence of internal-substring,
indel, global-homology or gene-family leakage. For long UTRs it intentionally
excludes suffix neighbors even if distal bases differ. These derived groups are
not authentic biological gene IDs; human transfer cannot be called gene-heldout.
If insufficient human examples remain, record NO-GO for that cohort rather than
weakening exclusion. Random task may still be useful as an independent track.

Encoder contract:full25–100nt sequence retained; right-aligned4x100zero tensor
and explicit validity mask. Zero padding is a tensor operation, not invented
bases/N labels. Any future trainer must honor the mask at feature/normalization
and pooling stages and fit target statistics only on TRAIN. Existing50nt
Gated37k is unchanged and must reject variable lengths at its public interface.
This stage prepares data only: no fitted model or quality superiority claimed.
