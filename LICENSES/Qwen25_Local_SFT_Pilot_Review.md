# Qwen2.5 measured-task local LoRA pilot

Base: Qwen Team,Qwen/Qwen2.5-0.5B,immutable revision
060db6499f32faf8b98477b0a26969ef7d8b9987.
The pinned author model card declares Apache-2.0:
https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/060db6499f32faf8b98477b0a26969ef7d8b9987/README.md
and links the model license. Retain Qwen attribution/license/notice for any
separate future distribution. No author training code was copied;Transformers
and PEFT use the existing installed native backend with trust_remote_code=false.

Weights/tokenizer/config already exist locally;the base lock SHA inventory is
artifacts/research_sft_v1/qwen05_base_lock.json. New LoRA is a derivative adapter,
not an independently pretrained base and not a540k-parameter total model.

Data: existing reviewed TDC Ames measured TRAIN/development assembly,
configs/hub/sources_v16.json idtdc.ames and LICENSES/data_registry.csv#tdc_admet.
Model license does not override original measurement/data reuse terms.
Decision for this combined task artifact:LOCAL_USE only,no automatic model/data
redistribution clearance. No patient information,no clinical-response claim,
no generated biological labels or teacher explanations.

Run: artifacts/research_sft_pilot_v2. Original invalid generation/evaluation
receipts are preserved;native-turn stopping is separately documented/versioned.
All exported TRAIN/evaluation rows and weights remain in ignored caches.
