# Castillo-Hair2024 random-end RNA: source and evaluation scope

Reviewed2026-12-06. Author DATA record,not a software-license inference:
https://zenodo.org/records/11398662 . Its metadata explicitly declaresCCBY4.
Attribution:Castillo-Hair et al.,Nature Communications15,5284(2024),
https://doi.org/10.1038/s41467-024-49508-2 ,andZenodo10.5281/zenodo.11398662.
License:https://creativecommons.org/licenses/by/4.0/ . No author endorsement.
Primary study context:https://pmc.ncbi.nlm.nih.gov/articles/PMC11189900/ .

Only Source Data/Fig S13.csv andFig S14.csv acquired fromSource Data.zip:
49,436,001 and49,541,904uncompressedbytes. The selected members contain random-end
N25(two experimental replicates) andN50(one replicate) reporter-library data,
not gene-editing outcome tables. File headers explicitly identify UTR,Reads and
MRL fields. Chemistry is unmodifiedU per study,HEK293T/eGFP;the 5primeleader
context differs from Sample2019. Newexperimental libraries/same researchgroup,
not independent laboratory. No author models or code acquired/executed.

Transfer acquisition:34,874,916HTTPbytes,strict206Content-Range/boundedmembers,
ZIPCRC32checked per complete member andlocalSHA256 saved. Full76,616,847byte
archive was not saved or downloaded;publisher archiveMD5 is DECLARED,NOT VERIFIED.
Do not describe the individual memberSHA256 as publisher-provided checksums.
All rawCSV,archive previews and artifacts remain ignored;no automatic publication.

Transforms:exact directionalACGT25/50 only,no trimming,repair,reverse-complement
or artificialprefix. ReadQC>=100 ineachN25replicate/N50sample. Invalid structures
are quarantined before suffix grouping. Whole source input libraries are grouped
before readQC under CDS-proximalsuffix25/exact-or-Hamming1 components;components
neighboring prior435/436/443UTR/mother or4084997inputs excluded. These derived
components are NOT authentic geneIDs,indel/global-homology or laboratory exclusion.
N25processedMRL_avg is used as provided,not averaged/recomputed by us;N50usesMRL.
Only finiteMRL may score,with a predeclared1%maximum invalid fraction and1000row
minimum. No clipping/calibration against new outcomes or new model training.

The new authorCCBY4grant does NOT relicense earlier Sample2019 training inputs
or existing RNAweights. Their LOCAL_USE/publication limitations remain. The
owner's Apache2preference for own publishableweights is not an override of source
rights. This stage evaluates frozen own models only and publishes neither.

Other candidates:the HFmrl-sample redistribution is Sample2019 again,not a fresh
cohort;DART'sribosomerecruitment scores are a different endpoint and not MRL labels.
Those candidates do not enter this measured cross-leader confirmation.
