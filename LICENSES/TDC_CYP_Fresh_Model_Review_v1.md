# Six fresh CYP experts: selected source and own-weight scope

Reviewed2026-12-06. Only CYP2C9/CYP2D6/CYP3A4 substrate CarbonMangels and
Veith inhibition endpoints listed in configs/rights/tdc_admet_v1.json.
Primary publisher dataset declarations and upstream references:
https://tdcommons.ai/single_pred_tasks/adme/ . Benchmark definitions:
https://tdcommons.ai/benchmark/admet_group/overview/ . Attribution:TDC,
Huang et al.,Therapeutics Data Commons,and the endpoint-specific original
studies linked by the publisher. No endorsement.

The recorded publisher declarations for these six datasets are CC-BY-4.0,
https://creativecommons.org/licenses/by/4.0/ . See the pinned evidence and
limits in LICENSES/TDC_ADMET_Endpoint_Review_v1.md. This is the existing
operational source review,not a blanket legal warranty or clearance of other
TDC datasets. The fifteen ambiguous endpoint holds are unchanged.

This stage trains only fresh own fingerprint/descriptor networks;no author
code,base weights,teacher or old project checkpoints imported. Transformations:
existing repaired archived train_val,own scaffold-group TRAIN/VAL,whole
isomeric molecular inputs,Morgan2048radius2/chirality,eightRDKitdescriptors,
TRAIN-only descriptor normalization,unweightedbinaryBCE,threefixedseeds.
Test rows/order/repeats retained;invalid input policy fixedTRAINpositiveprior.
All six prediction sets preceded first numeric test decoding in this stage.
Archive provenance is inherited,not freshly authenticated or a new study.

Own newly trained tensors may use the owner's Apache-2.0 default with exact
identities and this source notice. Source data remain CC-BY-4.0;no raw/train/
VAL/test table or third-party weights are included in the inference package.
Preserve the attribution,source links and transformation notice. The models
predict binary source labels,not calibrated clinical risk or physical clearance.
All positive and negative comparisons must accompany the research release;
no overall superiority or official-leaderboard claim. No automatic upload.
