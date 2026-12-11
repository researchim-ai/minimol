"""Agent-facing research tools over existing data/model workflows; no actor required."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from minimol.hub.core import WORKSPACE, cache_destination, digest, read_json, write_json
from minimol.lab_study_tools import TOOLS as LAB_STUDY_TOOLS
from minimol.tracking import sha256_file

# Each entry describes an existing CLI, never an arbitrary shell command.
TOOLS = {
    'dataset.index': dict(command=['minimol.agent_data', 'index'], required={}, optional={}, output='data.json', implicit_inputs=['configs/data/access_v3.json']),
    'dataset.available': dict(command=['minimol.agent_data', 'available'], required={}, optional={}, output='data.json', implicit_inputs=['configs/data/access_v3.json']),
    'dataset.show': dict(command=['minimol.agent_data', 'show'], required={'source': '--source'}, optional={}, output='data.json', implicit_inputs=['configs/data/access_v3.json']),
    'dataset.verify': dict(command=['minimol.agent_data', 'verify'], required={'source': '--source'}, optional={}, output='data.json', implicit_inputs=['configs/data/access_v3.json']),
    'dataset.fetch': dict(command=['minimol.agent_data', 'fetch'], required={'source': '--source', 'asset': '--asset'}, optional={}, output='data.json', implicit_inputs=['configs/data/access_v3.json']),
    'rna.native.inspect': dict(command=['minimol.agent_rna', 'inspect'], required={'bundle': '--bundle'}, optional={}, output='model.json'),
    'rna.native.replay': dict(command=['minimol.agent_rna', 'replay'], required={'predictions': '--predictions', 'reference': '--reference'}, optional={}, output='replay.json'),
    'rna.mrna.single.predict': dict(command=['minimol.mrna_runtime', '--single'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'rna.mrna.ensemble.predict': dict(command=['minimol.mrna_runtime'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'rna.stability.single.predict': dict(command=['minimol.rna_stability_inference', '--single'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'rna.stability.ensemble.predict': dict(command=['minimol.rna_stability_inference'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'rna.mrna.data.prepare': dict(command=['minimol.research_mrna_context', 'prepare'], required={'config': None}, optional={}, output='data'),
    'rna.mrna.controls': dict(command=['minimol.research_mrna_context', 'controls'], required={'config': None}, optional={}, output='controls'),
    'rna.mrna.train': dict(command=['minimol.research_mrna_context', 'train'], required={'config': None, 'seed': '--seed'}, optional={}, output='training'),
    'rna.stability.data.prepare': dict(command=['minimol.research_rna_stability', 'prepare'], required={'config': '--config'}, optional={}, output='data'),
    'rna.stability.train': dict(command=['minimol.research_rna_stability', 'train'], required={'config': '--config', 'run': '--prepared'}, optional={}, output='training'),
    'cyp.bundle.build': dict(command=['minimol.research_cyp_bundle'], required={'config': None}, optional={}, output='package'),
    'cyp.native.predict': dict(command=['minimol.cyp_runtime'], required={'bundle': None,'input':'--input'}, optional={}, output='predictions.json'),
    'cyp.development.verify': dict(command=['minimol.research_cyp_verify'], required={'config': None}, optional={}, output='verification'),
    'cyp.test.predict': dict(command=['minimol.research_cyp_eval','predict'], required={'config': None}, optional={}, output='predictions'),
    'cyp.test.assess': dict(command=['minimol.research_cyp_eval','assess'], required={'run': None}, optional={}, output='assessment'),
    'cyp.test.verify': dict(command=['minimol.research_cyp_eval','verify'], required={'run': None}, optional={}, output='verification'),
    'cyp.data.prepare': dict(command=['minimol.research_cyp_data'], required={'config': None}, optional={}, output='data'),
    'cyp.train': dict(command=['minimol.research_cyp_train'], required={'config': None,'endpoint':'--endpoint'}, optional={'device':'--device'}, output='training'),
    'release.kit.v2.build': dict(command=['minimol.research_release_kit_v2','build'], required={'config': None}, optional={}, output='release'),
    'release.kit.v2.verify': dict(command=['minimol.research_release_kit_v2','verify'], required={'run': None}, optional={}, output='verification'),
    'release.kit.v2.installed.check': dict(command=['minimol.research_kit_installed'], required={'run': None}, optional={}, output='acceptance.json'),
    'runtime.v2.predict': dict(command=['minimol.runtime_v2'], required={'bundle': None,'input':'--input'}, optional={'profile':'--profile'}, output='predictions.json'),
    'rna.context.headers': dict(command=['minimol.research_rna_context_headers'], required={'config': None}, optional={}, output='review'),
    'rna.castillo.storage.build': dict(command=['minimol.research_rna_castillo_storage','build'], required={'config': None}, optional={}, output='study'),
    'rna.castillo.storage.verify': dict(command=['minimol.research_rna_castillo_storage','verify'], required={'run': None}, optional={}, output='verification'),
    'rna.castillo.storage.predict': dict(command=['minimol.rna_castillo_storage'], required={'bundle': None,'input':'--input'}, optional={}, output='predictions.json'),
    'rna.castillo.q8.build': dict(command=['minimol.research_rna_castillo_q8','build'], required={'config': None}, optional={}, output='package'),
    'rna.castillo.q8.verify': dict(command=['minimol.research_rna_castillo_q8','verify'], required={'run': None}, optional={}, output='verification'),
    'rna.castillo.q8.predict': dict(command=['minimol.rna_castillo_q8'], required={'bundle': None,'input':'--input'}, optional={}, output='predictions.json'),
    'rna.castillo.bundle.build': dict(command=['minimol.research_rna_castillo_bundle'], required={'config': None}, optional={}, output='package'),
    'rna.castillo.native.predict': dict(command=['minimol.rna_castillo_inference','predict'], required={'bundle': None,'input':'--input'}, optional={}, output='predictions.json'),
    'rna.castillo.fresh.predict': dict(command=['minimol.research_rna_castillo_fresh_eval','predict'], required={'config': None}, optional={}, output='predictions'),
    'rna.castillo.fresh.assess': dict(command=['minimol.research_rna_castillo_fresh_eval','assess'], required={'run': None}, optional={}, output='assessment'),
    'rna.castillo.fresh.verify': dict(command=['minimol.research_rna_castillo_fresh_eval','verify'], required={'run': None}, optional={}, output='verification'),
    'rna.castillo.continue.verify': dict(command=['minimol.research_rna_castillo_continue_verify'], required={'config': None}, optional={}, output='verification'),
    'rna.castillo.continue': dict(command=['minimol.research_rna_castillo_continue'], required={'config': None, 'seed': '--seed'}, optional={'device':'--device'}, output='model'),
    'rna.castillo.train.verify': dict(command=['minimol.research_rna_castillo_train_verify'], required={'config': None}, optional={}, output='verification'),
    'rna.castillo.train': dict(command=['minimol.research_rna_castillo_train'], required={'config': None, 'family': '--family', 'seed': '--seed'}, optional={'device':'--device', 'resume':'--resume', 'seconds':'--seconds'}, output='model'),
    'release.kit.build': dict(command=['minimol.research_release_kit','build'], required={'config': None}, optional={}, output='kit'),
    'release.kit.verify': dict(command=['minimol.research_release_kit','verify'], required={'run': None}, optional={}, output=None),
    'rna.castillo.data.prepare': dict(command=['minimol.research_rna_castillo_data'], required={'config': None}, optional={}, output='data'),
    'rna.castillo.partition': dict(command=['minimol.research_rna_castillo_partition'], required={'config': None}, optional={}, output='partition'),
    'rna.castillo.source.fetch': dict(command=['minimol.research_rna_castillo_source','fetch'], required={'config': None}, optional={}, output='source'),
    'rna.castillo.source.verify': dict(command=['minimol.research_rna_castillo_source','verify'], required={'run': None}, optional={}, output=None),
    'rna.castillo.inputs.prepare': dict(command=['minimol.research_rna_castillo_inputs'], required={'config': None}, optional={}, output='inputs'),
    'rna.castillo.predict': dict(command=['minimol.research_rna_castillo_eval','predict'], required={'config': None}, optional={'device':'--device'}, output='predictions'),
    'rna.castillo.assess': dict(command=['minimol.research_rna_castillo_assess','assess'], required={'config': None}, optional={}, output='assessment'),
    'rna.castillo.verify': dict(command=['minimol.research_rna_castillo_assess','verify'], required={'run': None}, optional={}, output='verification'),
    'mixture.descriptor.refit': dict(command=['minimol.mixture_descriptor_inference','refit'], required={'config': None}, optional={'device':'--device'}, output='refit'),
    'mixture.descriptor.bundle.verify': dict(command=['minimol.mixture_descriptor_inference','verify'], required={'bundle': None}, optional={}, output=None),
    'mixture.descriptor.predict': dict(command=['minimol.mixture_descriptor_inference','predict'], required={'bundle': None, 'input':'--input'}, optional={}, output='predictions.json'),
    'mixture.descriptor.verify': dict(command=['minimol.research_mixture_descriptor_verify'], required={'run': None}, optional={}, output='verification'),
    'mixture.descriptor.cv': dict(command=['minimol.research_mixture_descriptor'], required={'config': None}, optional={'device':'--device'}, output='cv'),
    'mixture.fullpass': dict(command=['minimol.research_mixture_fullpass','run'], required={'config': None}, optional={'device':'--device'}, output='fullpass'),
    'mixture.fullpass.verify': dict(command=['minimol.research_mixture_fullpass','verify'], required={'run': None}, optional={}, output='verification'),
    'mixture.cv.diagnose': dict(command=['minimol.research_mixture_cv_diagnostics'], required={'config': None}, optional={}, output='diagnostics'),
    'mixture.cv.verify': dict(command=['minimol.research_mixture_cv_verify'], required={'run': None}, optional={}, output='verification'),
    'mixture.folds.prepare': dict(command=['minimol.research_mixture_folds'], required={'config': None}, optional={}, output='folds'),
    'mixture.cv': dict(command=['minimol.research_mixture_cv'], required={'config': None}, optional={'device':'--device'}, output='cv'),
    'mixture.bundle.export': dict(command=['minimol.mixture_inference','export'], required={'config': None}, optional={}, output='export'),
    'mixture.bundle.verify': dict(command=['minimol.mixture_inference','verify'], required={'bundle': None}, optional={}, output=None),
    'mixture.predict': dict(command=['minimol.mixture_inference','predict'], required={'bundle': None, 'input':'--input'}, optional={}, output='predictions.json'),
    'mixture.source.fetch': dict(command=['minimol.research_mixture_source','fetch'], required={'config': None}, optional={}, output='source'),
    'mixture.source.verify': dict(command=['minimol.research_mixture_source','verify'], required={'run': None}, optional={}, output=None),
    'mixture.overlap.audit': dict(command=['minimol.research_mixture_audit'], required={'config': None}, optional={}, output='audit'),
    'mixture.data.prepare': dict(command=['minimol.research_mixture_data'], required={'config': None}, optional={}, output='data'),
    'mixture.baseline.train': dict(command=['minimol.research_mixture_baseline'], required={'config': None}, optional={}, output='controls'),
    'mixture.neural.screen': dict(command=['minimol.research_mixture_neural'], required={'config': None}, optional={'device':'--device'}, output='screen'),
    'bigsol.source.fetch': dict(command=['minimol.research_bigsol_fetch'], required={'config': None}, optional={}, output='receipt.json'),
    'bigsol.source.verify': dict(command=['minimol.research_bigsol_source', 'verify'], required={'run': None}, optional={}, output=None),
    'bigsol.data.prepare': dict(command=['minimol.research_bigsol_data'], required={'config': None}, optional={}, output='data'),
    'bigsol.overlap.audit': dict(command=['minimol.research_bigsol_overlap'], required={'config': None}, optional={}, output='overlap.json'),
    'solv.context.cv.refit': dict(command=['minimol.solv_context_cv_inference','refit'], required={'config': None}, optional={'device': '--device'}, output='refit'),
    'solv.context.cv.predict': dict(command=['minimol.solv_context_cv_inference','predict'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'solv.context.cv.verify': dict(command=['minimol.research_solv_context_cv_verify'], required={'run': None}, optional={}, output='verification'),
    'solv.context.cv': dict(command=['minimol.research_solv_context_cv'], required={'config': None}, optional={'device': '--device'}, output='cv'),
    'solv.context.folds': dict(command=['minimol.research_solv_context_folds'], required={'config': None}, optional={}, output='folds'),
    'solv.context.screen': dict(command=['minimol.research_solv_context'], required={'config': None}, optional={'device': '--device'}, output='screen'),
    'solv.context.regularized': dict(command=['minimol.research_solv_context_regularized'], required={'config': None}, optional={'device': '--device', 'run': '--screen'}, output='models'),
    'solv.context.assess': dict(command=['minimol.research_solv_context_assess'], required={'config': None}, optional={}, output='assessment'),
    'bigsol.baseline.train': dict(command=['minimol.research_bigsol_baseline'], required={'config': None}, optional={}, output='baseline'),
    'runtime.predict': dict(command=['minimol.runtime'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'release.license.build': dict(command=['minimol.research_release_license', 'build'], required={'config': None}, optional={}, output='preview'),
    'release.license.verify': dict(command=['minimol.research_release_license', 'verify'], required={'run': None}, optional={}, output=None),
    'protein.gb1.rank.screen': dict(command=['minimol.research_gb1_rank'], required={'config': None}, optional={'device': '--device'}, output='screen'),
    'protein.gb1.rank.confirm': dict(command=['minimol.research_gb1_rank'], required={'config': None, 'run': '--screen'}, optional={'device': '--device'}, output='confirmation'),
    'protein.gb1.rank.bundle.export': dict(command=['minimol.gb1_rank_inference', 'export'], required={'config': None}, optional={}, output='bundle'),
    'protein.gb1.rank.bundle.verify': dict(command=['minimol.gb1_rank_inference', 'verify'], required={'bundle': None}, optional={}, output=None),
    'protein.gb1.rank.predict': dict(command=['minimol.gb1_rank_inference', 'predict'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'protein.gb1.rank.assess': dict(command=['minimol.gb1_rank_inference', 'assess'], required={'config': None}, optional={}, output='assessment'),
    'bbb.calibration.fit': dict(command=['minimol.research_bbb_calibration'], required={'config': None}, optional={}, output='calibration'),
    'b3db.external.audit': dict(command=['minimol.research_b3db_external'], required={'config': None}, optional={}, output='audit.json'),
    'data.candidates.audit': dict(command=['minimol.research_candidate_sources'], required={'config': None}, optional={}, output='audit'),
    'release.preview.v2.build': dict(command=['minimol.research_release_preview_v2', 'build'], required={'config': None}, optional={}, output='preview'),
    'release.preview.v2.verify': dict(command=['minimol.research_release_preview_v2', 'verify'], required={'run': None}, optional={}, output=None),
    'release.preview.build': dict(command=['minimol.research_release_preview', 'build'], required={'config': None}, optional={}, output='preview'),
    'release.preview.verify': dict(command=['minimol.research_release_preview', 'verify'], required={'run': None}, optional={}, output=None),
    'protein.gb1.bundle.export': dict(command=['minimol.gb1_inference', 'export'], required={'config': None}, optional={}, output='bundle'),
    'protein.gb1.bundle.verify': dict(command=['minimol.gb1_inference', 'verify'], required={'bundle': None}, optional={}, output=None),
    'protein.gb1.predict': dict(command=['minimol.gb1_inference', 'predict'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'protein.gb1.strong-controls': dict(command=['minimol.research_gb1_checks', 'fit'], required={'config': None}, optional={}, output='controls'),
    'protein.gb1.strong-assess': dict(command=['minimol.research_gb1_checks', 'assess'], required={'config': None}, optional={}, output='assessment'),
    'solv.data.prepare': dict(command=['minimol.research_solv_data'], required={'config': None}, optional={}, output='data'),
    'solv.screen': dict(command=['minimol.research_solv'], required={'config': None}, optional={'device': '--device'}, output='screen'),
    'solv.confirm': dict(command=['minimol.research_solv'], required={'config': None, 'run': '--screen'}, optional={'device': '--device'}, output='confirmation'),
    'solv.assess': dict(command=['minimol.research_solv_assessment'], required={'config': None}, optional={}, output='assessment'),
    'solv.bundle.export': dict(command=['minimol.solv_inference', 'export'], required={'config': None}, optional={}, output='bundle'),
    'solv.bundle.verify': dict(command=['minimol.solv_inference', 'verify'], required={'bundle': None}, optional={}, output=None),
    'solv.predict': dict(command=['minimol.solv_inference', 'predict'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'b3db.data.prepare': dict(command=['minimol.research_b3db_data'], required={'config': None}, optional={}, output='data'),
    'b3db.screen': dict(command=['minimol.research_b3db_screen'], required={'config': None}, optional={'device': '--device'}, output='screen'),
    'b3db.confirm': dict(command=['minimol.research_b3db_confirmation'], required={'config': None}, optional={'device': '--device'}, output='confirmation'),
    'b3db.assess': dict(command=['minimol.research_b3db_assessment'], required={'config': None}, optional={}, output='assessment'),
    'b3db.bundle.export': dict(command=['minimol.b3db_inference', 'export'], required={'config': None}, optional={}, output='bundle'),
    'b3db.bundle.verify': dict(command=['minimol.b3db_inference', 'verify'], required={'bundle': None}, optional={}, output=None),
    'b3db.predict': dict(command=['minimol.b3db_inference', 'predict'], required={'bundle': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'b3db.source.fetch': dict(command=['minimol.research_b3db_source', 'fetch'], required={'config': None}, optional={}, output='source_receipt.json'),
    'b3db.source.audit': dict(command=['minimol.research_b3db_source', 'audit'], required={'run': None}, optional={}, output='audit.json'),
    'b3db.source.verify': dict(command=['minimol.research_b3db_source', 'verify'], required={'run': None}, optional={}, output=None),
    'rights.audit': dict(command=['minimol.research_rights', 'audit'], required={}, optional={}, output='rights.json'),
    'rights.check': dict(command=['minimol.research_rights', 'check'], required={'config': None}, optional={}, output='rights.json'),
    'admet.rank.train': dict(command=['minimol.research_admet_rank', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'device': '--device'}, output='model'),
    'admet.rank.controls': dict(command=['minimol.research_admet_rank', 'controls'], required={'protocol': None}, optional={}, output='controls'),
    'admet.rank.bundle.export': dict(command=['minimol.admet_rank_inference', 'export'], required={'config': None}, optional={}, output='bundle'),
    'admet.rank.bundle.verify': dict(command=['minimol.admet_rank_inference', 'verify'], required={'bundle': None}, optional={}, output=None),
    'admet.rank.assess': dict(command=['minimol.research_admet_rank_assessment'], required={'config': None}, optional={}, output='assessment'),
    'admet.continuous.train': dict(command=['minimol.research_admet_continuous', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'device': '--device'}, output='model'),
    'admet.continuous.controls': dict(command=['minimol.research_admet_continuous_checks', 'controls'], required={'protocol': None}, optional={}, output='controls'),
    'admet.continuous.recover-controls': dict(command=['minimol.research_admet_continuous_checks', 'recover'], required={'run': None, 'protocol': '--protocol'}, optional={}, output='controls'),
    'admet.continuous.bundle.export': dict(command=['minimol.admet_continuous_inference', 'export'], required={'config': None}, optional={}, output='bundle'),
    'admet.continuous.bundle.verify': dict(command=['minimol.admet_continuous_inference', 'verify'], required={'bundle': None}, optional={}, output=None),
    'admet.continuous.assess': dict(command=['minimol.research_admet_continuous_assessment'], required={'config': None}, optional={}, output='assessment'),
    'lipo.bundle.export': dict(command=['minimol.lipo_inference', 'export'], required={'config': None}, optional={}, output='bundle'),
    'lipo.bundle.verify': dict(command=['minimol.lipo_inference', 'verify'], required={'bundle': None}, optional={}, output=None),
    'lipo.assess': dict(command=['minimol.research_lipo_assessment'], required={'config': None}, optional={}, output='assessment'),
    'lipo.train': dict(command=['minimol.research_lipo', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'device': '--device'}, output='model'),
    'lipo.controls': dict(command=['minimol.research_lipo', 'controls'], required={'protocol': None}, optional={}, output='controls'),
    'bbb.linear.export': dict(command=['minimol.bbb_linear_inference'], required={'config': None}, optional={}, output='bundle'),
    'bbb.bundle.export': dict(command=['minimol.bbb_inference', 'export'], required={'config': None}, optional={}, output='bundle'),
    'bbb.bundle.verify': dict(command=['minimol.bbb_inference', 'verify'], required={'bundle': None}, optional={}, output=None),
    'bbb.train': dict(command=['minimol.research_bbb', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'device': '--device'}, output='model'),
    'bbb.controls': dict(command=['minimol.research_bbb', 'controls'], required={'config': None}, optional={}, output='controls'),
    'bbb.ensemble': dict(command=['minimol.research_bbb', 'ensemble'], required={'config': None}, optional={}, output='ensemble'),
    'bbb.assess': dict(command=['minimol.research_bbb_assessment'], required={'config': None}, optional={}, output='assessment'),
    'admet.canonical.prepare': dict(command=['minimol.research_admet_canonical', 'prepare'], required={'config': None}, optional={}, output='data'),
    'admet.canonical.verify': dict(command=['minimol.research_admet_canonical', 'verify'], required={'run': None}, optional={}, output=None),
    'retro.propose': dict(command=['minimol.research_retro_tools'], required={'config': None}, optional={}, output='options.json'),
    'retro.prepare': dict(command=['minimol.research_retro_data'], required={'config': None}, optional={}, output='data'),
    'retro.train': dict(command=['minimol.research_retro_train', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'kind': '--kind', 'device': '--device', 'seconds': '--seconds'}, output='model'),
    'retro.verify': dict(command=['minimol.research_retro_train', 'verify'], required={'run': None}, optional={}, output=None),
    'retro.ensemble': dict(command=['minimol.research_retro_eval', 'build'], required={'config': None}, optional={}, output='ensemble'),
    'retro.verify-ensemble': dict(command=['minimol.research_retro_eval', 'verify'], required={'run': None}, optional={}, output=None),
    'retro.assess-internal': dict(command=['minimol.research_retro_eval', 'assess'], required={'config': None}, optional={}, output='assessment'),
    'retro.search': dict(command=['minimol.research_retro_search'], required={'config': None}, optional={}, output='search'),
    'retro.solve': dict(command=['minimol.research_retro_task'], required={'config': None}, optional={}, output='route.json'),
    'cell.prepare': dict(command=['minimol.research_cell_vlm', 'prepare'], required={'run': None}, optional={}, output='data'),
    'cell.train': dict(command=['minimol.research_cell_vlm', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'kind': '--kind', 'device': '--device', 'seconds': '--seconds'}, output='model'),
    'cell.verify': dict(command=['minimol.research_cell_vlm', 'verify'], required={'run': None}, optional={}, output=None),
    'cell.ensemble': dict(command=['minimol.research_cell_vlm_eval', 'build'], required={'config': None}, optional={}, output='ensemble'),
    'cell.verify-ensemble': dict(command=['minimol.research_cell_vlm_eval', 'verify'], required={'run': None}, optional={}, output=None),
    'cell.assess': dict(command=['minimol.research_cell_vlm_assessment_v2'], required={'config': None}, optional={}, output='assessment'),
    'cell.parity': dict(command=['minimol.research_cell_vlm_checks', 'parity'], required={'protocol': None}, optional={'device': '--device'}, output='parity.json'),
    'cell.metrics-correction': dict(command=['minimol.research_cell_vlm_checks', 'correct'], required={'run': None, 'protocol': '--protocol'}, optional={}, output='assessment'),
    'retro.corpus.audit-train': dict(command=['minimol.research_retro_verify', 'audit-train'], required={'run': None, 'reference': '--public-source'}, optional={'limit': '--limit'}, output='audit'),
    'retro.corpus.verify': dict(command=['minimol.research_retro_terminal'], required={'run': None, 'input': '--task', 'predictions': '--submission'}, optional={}, output='verdict.json'),
    'llm.pilot.classify': dict(command=['minimol.research_llm_binary'], required={'run': None, 'device': '--device'}, optional={'variant': '--variant', 'max_rows': '--max-rows', 'seconds': '--seconds'}, output='classification'),
    'rank.assay.prepare': dict(command=['minimol.research_assay_rank', 'prepare'], required={'assembly': None}, optional={}, output='data'),
    'rank.assay.train': dict(command=['minimol.research_assay_rank', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'device': '--device', 'seconds': '--seconds'}, output='model'),
    'rank.assay.verify': dict(command=['minimol.research_assay_rank', 'verify'], required={'run': None}, optional={}, output=None),
    'rank.assay.controls': dict(command=['minimol.research_assay_rank_eval', 'controls'], required={'protocol': None}, optional={}, output='controls'),
    'rank.assay.ensemble': dict(command=['minimol.research_assay_rank_eval', 'build'], required={'config': None}, optional={}, output='ensemble'),
    'rank.assay.verify-ensemble': dict(command=['minimol.research_assay_rank_eval', 'verify'], required={'run': None}, optional={}, output=None),
    'rank.assay.assess': dict(command=['minimol.research_assay_rank_eval', 'assess'], required={'config': None}, optional={}, output='assessment'),
    'rank.assay.linear-export': dict(command=['minimol.research_rank_linear', 'build'], required={'run': None}, optional={}, output='model'),
    'rank.assay.linear-verify': dict(command=['minimol.research_rank_linear', 'verify'], required={'run': None}, optional={}, output=None),
    'llm.pilot.train': dict(command=['minimol.research_llm_pilot', 'train'], required={'config': None, 'device': '--device'}, optional={}, output='model'),
    'llm.pilot.verify': dict(command=['minimol.research_llm_pilot', 'verify'], required={'run': None, 'device': '--device'}, optional={}, output=None),
    'llm.pilot.generate': dict(command=['minimol.research_llm_pilot', 'generate'], required={'run': None, 'device': '--device'}, optional={'variant': '--variant', 'max_rows': '--max-rows', 'max_new_tokens': '--max-new-tokens', 'seconds': '--seconds'}, output='generation'),
    'davis.prepare': dict(command=['minimol.research_davis_data'], required={'run': None}, optional={}, output='data'),
    'davis.controls': dict(command=['minimol.research_davis_models', 'controls'], required={'protocol': None}, optional={}, output='controls'),
    'davis.train': dict(command=['minimol.research_davis_models', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'device': '--device', 'seconds': '--seconds', 'kind': '--kind'}, output='model'),
    'davis.verify': dict(command=['minimol.research_davis_models', 'verify'], required={'run': None}, optional={}, output=None),
    'davis.ensemble': dict(command=['minimol.research_davis_ensemble', 'build'], required={'config': None}, optional={}, output='ensemble'),
    'davis.verify-ensemble': dict(command=['minimol.research_davis_ensemble', 'verify'], required={'run': None}, optional={}, output=None),
    'davis.assess': dict(command=['minimol.research_davis_ensemble', 'assess'], required={'config': None}, optional={}, output='assessment'),
    'cds.reference.ensemble': dict(command=['minimol.research_cds_ensemble', 'build'], required={'config': None}, optional={}, output='ensemble'),
    'cds.reference.prepare': dict(command=['minimol.research_cds_data'], required={'run': None}, optional={}, output='data'),
    'cds.reference.control': dict(command=['minimol.research_cds_reference', 'baseline'], required={'protocol': None}, optional={}, output='control'),
    'cds.reference.train': dict(command=['minimol.research_cds_reference', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'device': '--device', 'seconds': '--seconds'}, output='model'),
    'cds.reference.verify': dict(command=['minimol.research_domain_checks', 'cds-verify'], required={'run': None}, optional={}, output=None),
    'cds.reference.verify-data': dict(command=['minimol.research_domain_checks', 'cds-data'], required={'run': None}, optional={}, output=None),
    'cds.reference.assess': dict(command=['minimol.research_domain_checks', 'cds-assess'], required={'config': None}, optional={}, output='assessment'),
    'protein.gb1.assess': dict(command=['minimol.research_domain_checks', 'gb1-assess'], required={'config': None}, optional={}, output='assessment'),
    'protein.gb1.prepare': dict(command=['minimol.research_gb1', 'prepare'], required={'run': None}, optional={}, output='data'),
    'protein.gb1.controls': dict(command=['minimol.research_gb1', 'controls'], required={'protocol': None}, optional={}, output='controls'),
    'protein.gb1.train': dict(command=['minimol.research_gb1', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={'device': '--device', 'seconds': '--seconds'}, output='model'),
    'protein.gb1.verify': dict(command=['minimol.research_gb1', 'verify'], required={'run': None}, optional={}, output=None),
    'protein.gb1.ensemble': dict(command=['minimol.research_gb1_ensemble', 'build'], required={'config': None}, optional={}, output='ensemble'),
    'model.coverage': dict(command=['minimol.hub', 'model-coverage'], required={}, optional={'config': '--coverage'}, output='coverage.json'),
    'rna.bundle.export': dict(command=['minimol.research_rna_bundle', 'export'], required={'config': None}, optional={}, output='bundle'),
    'rna.bundle.verify': dict(command=['minimol.research_rna_bundle', 'verify'], required={'bundle': None}, optional={}, output=None),
    'rna.bundle.benchmark': dict(command=['minimol.research_rna_bundle', 'benchmark'], required={'bundle': None}, optional={}, output='benchmark.json'),
    'model.recover': dict(command=['minimol.research_model_recovery', 'recover'], required={'config': None}, optional={}, output='model'),
    'model.verify-recovered': dict(command=['minimol.research_model_recovery', 'verify'], required={'run': None}, optional={}, output=None),
    'model.replay-recovered': dict(command=['minimol.research_model_recovery', 'replay'], required={'config': None, 'run': '--run'}, optional={}, output='replay.json'),
    'data.list': dict(command=['minimol.hub', 'list'], required={}, optional={'query': '--query', 'domain': '--domain'}, output=None),
    'data.show': dict(command=['minimol.hub', 'show'], required={'source': None}, optional={}, output=None),
    'data.verify': dict(command=['minimol.hub', 'verify'], required={'assembly': None}, optional={}, output=None),
    'data.profile': dict(command=['minimol.hub', 'profile'], required={'assembly': None}, optional={}, output='profile.json'),
    'ml.baseline': dict(command=['minimol.hub', 'baseline'], required={'assembly': None}, optional={}, output='model'),
    'ml.compare': dict(command=['minimol.hub', 'compare'], required={'assembly': None}, optional={}, output='comparison'),
    'rna.baseline': dict(command=['minimol.hub', 'rna-baseline'], required={'assembly': None}, optional={}, output='model'),
    'model.predict': dict(command=['minimol.hub', 'predict'], required={'run': None, 'input': '--input'}, optional={}, output='predictions.json'),
    'model.list': dict(command=['minimol.hub', 'models'], required={}, optional={'registry': '--registry'}, output=None),
    'data.contract': dict(command=['minimol.research_specs', 'inspect'], required={'assembly': None}, optional={'backend': '--backend', 'reference': '--reference'}, output='contract'),
    'ml.neural': dict(command=['minimol.hub', 'neural'], required={'assembly': None, 'reference': '--reference'}, optional={'seconds': '--seconds', 'max_epochs': '--max-epochs'}, output='model'),
    'data.export-chat': dict(command=['minimol.research_data', 'export'], required={'bundle': None}, optional={'max_train': '--max-train', 'max_validation': '--max-validation'}, output='chat_data'),
    'data.verify-chat': dict(command=['minimol.research_data', 'verify'], required={'export': None}, optional={}, output=None),
    'model.score-task': dict(command=['minimol.research_data', 'score'], required={'export': None, 'predictions': '--predictions'}, optional={}, output='score.json'),
    'llm.preflight': dict(command=['minimol.research_sft', 'preflight'], required={'config': None}, optional={}, output=None),
    'llm.train': dict(command=['minimol.research_sft', 'train'], required={'config': None}, optional={}, output='sft_model'),
    'llm.verify': dict(command=['minimol.research_sft', 'verify'], required={'run': None}, optional={}, output=None),
    'llm.generate': dict(command=['minimol.research_sft', 'generate'], required={'run': None}, optional={'variant': '--variant', 'max_rows': '--max-rows', 'max_new_tokens': '--max-new-tokens', 'seconds': '--seconds'}, output='generation'),
    'ml.regression.experiment': dict(command=['minimol.research_regression', 'experiment'], required={'bundle': None}, optional={'epochs': '--epochs', 'seconds': '--seconds'}, output='experiment.json'),
    'ml.regression.preflight': dict(command=['minimol.research_regression', 'preflight'], required={'config': None}, optional={}, output=None),
    'ml.regression.train': dict(command=['minimol.research_regression', 'train'], required={'config': None}, optional={}, output='model'),
    'ml.regression.verify': dict(command=['minimol.research_regression', 'verify'], required={'run': None}, optional={}, output=None),
    'ml.series.run': dict(command=['minimol.research_series', 'run'], required={'protocol': None}, optional={}, output='series'),
    'ml.series.verify': dict(command=['minimol.research_series', 'verify'], required={'suite': None}, optional={}, output=None),
    'rna.encoder.experiment': dict(command=['minimol.research_rna_encoder', 'experiment'], required={'reference': None}, optional={'epochs': '--epochs', 'seconds': '--seconds'}, output='experiment.json'),
    'rna.encoder.preflight': dict(command=['minimol.research_rna_encoder', 'preflight'], required={'config': None}, optional={}, output=None),
    'rna.encoder.train': dict(command=['minimol.research_rna_encoder', 'train'], required={'config': None}, optional={}, output='model'),
    'rna.transfer-lengths.report': dict(command=['minimol.research_rna_transfer_lengths', 'report'], required={'run': None}, optional={}, output='lengths'),
    'rna.transfer-lengths.verify': dict(command=['minimol.research_rna_transfer_lengths', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.transfer-assessment.freeze': dict(command=['minimol.research_rna_transfer_evaluation', 'freeze'], required={'config': None, 'plan': '--plan'}, optional={}, output='lock'),
    'rna.transfer-assessment.evaluate': dict(command=['minimol.research_rna_transfer_evaluation', 'evaluate'], required={'run': None}, optional={}, output='evaluation'),
    'rna.transfer-assessment.verify': dict(command=['minimol.research_rna_transfer_evaluation', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.ensemble.build': dict(command=['minimol.research_rna_compact_ensemble', 'build'], required={'config': None, 'plan': '--plan'}, optional={'family': '--family'}, output='ensemble'),
    'rna.ensemble.verify': dict(command=['minimol.research_rna_compact_ensemble', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.pretrained.summarize': dict(command=['minimol.research_rna_transfer_recipe', 'summarize'], required={'config': None}, optional={}, output='summary'),
    'rna.pretrained.verify-summary': dict(command=['minimol.research_rna_transfer_recipe', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.pretrained.train': dict(command=['minimol.research_rna_pretrained', 'train'], required={'config': None}, optional={'device': '--device', 'seconds': '--seconds', 'resume': '--resume', 'epoch_budget': '--epoch-budget'}, output='model'),
    'rna.pretrained.verify': dict(command=['minimol.research_rna_pretrained', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.quality.summarize': dict(command=['minimol.research_rna_quality', 'summarize'], required={'config': None}, optional={}, output='summary'),
    'rna.quality.verify': dict(command=['minimol.research_rna_quality', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.grouped.train': dict(command=['minimol.research_rna_grouped', 'train'], required={'config': None}, optional={'device': '--device', 'seconds': '--seconds', 'resume': '--resume', 'epoch_budget': '--epoch-budget'}, output='model'),
    'rna.grouped.verify': dict(command=['minimol.research_rna_grouped', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.convergence.train': dict(command=['minimol.research_rna_convergence', 'train'], required={'config': None}, optional={'device': '--device', 'seconds': '--seconds', 'resume': '--resume', 'epoch_budget': '--epoch-budget'}, output='model'),
    'rna.convergence.verify': dict(command=['minimol.research_rna_convergence', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.readout.train': dict(command=['minimol.research_rna_readout', 'train'], required={'config': None}, optional={'device': '--device', 'seconds': '--seconds', 'resume': '--resume', 'epoch_budget': '--epoch-budget'}, output='model'),
    'rna.readout.verify': dict(command=['minimol.research_rna_readout', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.readout.summarize': dict(command=['minimol.research_rna_readout', 'summarize'], required={'config': None}, optional={}, output='summary'),
    'rna.readout.verify-summary': dict(command=['minimol.research_rna_readout', 'verify-summary'], required={'run': None}, optional={}, output=None),
    'rna.masked.freeze': dict(command=['minimol.research_rna_masked_eval', 'freeze'], required={'config': None}, optional={}, output='lock'),
    'rna.masked.evaluate': dict(command=['minimol.research_rna_masked_eval', 'evaluate'], required={'run': None}, optional={}, output='evaluation'),
    'rna.masked.verify-evaluation': dict(command=['minimol.research_rna_masked_eval', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.masked.train': dict(command=['minimol.research_rna_masked', 'train'], required={'config': None}, optional={'device': '--device', 'seconds': '--seconds', 'resume': '--resume', 'epoch_budget': '--epoch-budget'}, output='model'),
    'rna.masked.verify': dict(command=['minimol.research_rna_masked', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.variable.prepare': dict(command=['minimol.research_rna_variable', 'prepare'], required={'config': None}, optional={}, output='data'),
    'rna.variable.verify': dict(command=['minimol.research_rna_variable', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.designed.prepare': dict(command=['minimol.research_rna_designed', 'prepare'], required={'config': None}, optional={}, output='data'),
    'rna.designed.evaluate': dict(command=['minimol.research_rna_designed', 'evaluate'], required={'run': None}, optional={}, output='evaluation'),
    'rna.designed.verify': dict(command=['minimol.research_rna_designed', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.confirm.train': dict(command=['minimol.research_rna_confirmation', 'train'], required={'config': None}, optional={'device': '--device', 'seconds': '--seconds', 'resume': '--resume', 'epoch_budget': '--epoch-budget'}, output='model'),
    'rna.confirm.verify': dict(command=['minimol.research_rna_confirmation', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.confirm.summarize': dict(command=['minimol.research_rna_confirmation', 'summarize'], required={'config': None}, optional={}, output='summary'),
    'rna.confirm.verify-summary': dict(command=['minimol.research_rna_confirmation', 'verify-summary'], required={'run': None}, optional={}, output=None),
    'rna.dev.prepare': dict(command=['minimol.research_rna_development', 'prepare'], required={'run': None}, optional={}, output='data'),
    'rna.dev.train': dict(command=['minimol.research_rna_development', 'train'], required={'config': None}, optional={'device': '--device', 'seconds': '--seconds', 'resume': '--resume', 'epoch_budget': '--epoch-budget'}, output='model'),
    'rna.dev.verify': dict(command=['minimol.research_rna_development', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.dev.summarize': dict(command=['minimol.research_rna_development', 'summarize'], required={'config': None}, optional={}, output='summary'),
    'rna.rank.prepare': dict(command=['minimol.research_rna_rank', 'prepare'], required={}, optional={}, output='data'),
    'rna.rank.train': dict(command=['minimol.research_rna_rank', 'train'], required={'run': None, 'architecture': '--architecture'}, optional={'device': '--device', 'seconds': '--seconds', 'resume': '--resume', 'epoch_budget': '--epoch-budget'}, output='model'),
    'rna.rank.freeze': dict(command=['minimol.research_rna_rank', 'freeze-config'], required={'config': None}, optional={}, output='lock'),
    'rna.rank.evaluate': dict(command=['minimol.research_rna_rank', 'evaluate'], required={'run': None}, optional={}, output='evaluation'),
    'rna.rank.verify': dict(command=['minimol.research_rna_rank', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.transfer.freeze': dict(command=['minimol.research_rna_transfer', 'freeze'], required={'config': None}, optional={}, output='lock'),
    'rna.transfer.prepare': dict(command=['minimol.research_rna_transfer', 'prepare'], required={'run': None}, optional={}, output='data'),
    'rna.transfer.evaluate': dict(command=['minimol.research_rna_transfer', 'evaluate'], required={'run': None}, optional={}, output='evaluation'),
    'rna.transfer.verify': dict(command=['minimol.research_rna_transfer', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.recipe.summarize': dict(command=['minimol.research_rna_evaluation', 'summarize'], required={'config': None}, optional={}, output='summary'),
    'rna.evaluation.freeze': dict(command=['minimol.research_rna_evaluation', 'freeze'], required={'config': None, 'bundle': '--summary'}, optional={}, output='lock'),
    'rna.evaluation.run': dict(command=['minimol.research_rna_evaluation', 'evaluate'], required={'run': None}, optional={}, output='evaluation'),
    'rna.evaluation.verify': dict(command=['minimol.research_rna_evaluation', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.recipe.train': dict(command=['minimol.research_rna_recipe', 'train'], required={'protocol': None, 'seed': '--seed'}, optional={}, output='model'),
    'rna.recipe.verify': dict(command=['minimol.research_rna_recipe', 'verify'], required={'run': None}, optional={}, output=None),
    'rna.series.run': dict(command=['minimol.research_rna_series', 'run'], required={'protocol': None}, optional={}, output='series'),
    'rna.series.verify': dict(command=['minimol.research_rna_series', 'verify'], required={'suite': None}, optional={}, output=None),
    'rna.encoder.verify': dict(command=['minimol.research_rna_encoder', 'verify'], required={'run': None}, optional={}, output=None),
}


# Lab Alpha composes the existing runner/session engine.
TOOLS.update(LAB_STUDY_TOOLS)


class Request(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: str = 'minimol_research_request_v1'
    operation: str
    parameters: dict[str, str] = Field(default_factory=dict)
    wall_seconds: int = Field(default=60, ge=1, le=1800)


def capabilities():
    return dict(schema='minimol_research_tools_v1', purpose='agent-led molecular and biological research',
                tools={key: dict(required=list(v['required']), optional=list(v['optional']),
                                 output=v['output'], command=['python', '-m', *v['command']],
                                 implicit_inputs=v.get('implicit_inputs', [])) for key, v in TOOLS.items()},
                workflows=dict(
                    datasets='structured dataset.index/available/show/verify/fetch with recorded paths/terms/checksums; catalog, lock, recipe, assembly and audit via minimol.hub',
                    ml='CPU baselines,own molecular/RNA regressors,compact RNA sequence models,GB1 protein-fitness MLPs and real-reference CDS CNNs,censored Davis binding and matched WT/mutant potentials;matched controls,cards and inference',
                    llm='local causal-LM completion-only LoRA:preflight/train/native reload/generation plus measured-task numeric scoring; legacy CPU runner plus explicit GPU0 llm.pilot.* adapter with35%memory cap; QLoRA/DDP not implemented in this backend',
                    vlm='closed-vocabulary BloodMNIST cell image/text retrieval trainer,controls and evaluation; generative/open-vocabulary VLM not implemented',
                    rna_native='Sugimoto observed-region MRL and human/mouse aggregate stability PC1: bundle/input-schema inspection, explicit-context single/ensemble prediction, native replay; frozen TRAIN/VAL preparation and bounded training; no test assessment operation added by these routes',
                    custom_research='agent edits code and runs research through development tools; no arbitrary-code operation in this runner'),
                scope='local process orchestration and receipts; not an agent model or a security sandbox',
                actor_or_reinforce_required=False)


def prepare(request, out):
    request = Request.model_validate(request)
    if request.schema_version != 'minimol_research_request_v1' or request.operation not in TOOLS:
        raise ValueError('unsupported research request schema/operation')
    if request.wall_seconds > 300 and request.operation not in {'rna.stability.train', 'b3db.screen', 'solv.screen', 'protein.gb1.rank.screen', 'solv.context.screen', 'solv.context.cv', 'mixture.cv', 'mixture.fullpass', 'mixture.descriptor.cv', 'rna.castillo.predict'}:
        raise ValueError('only explicitly bounded training/screen operations, including RNA stability, support a runner budget over 300 seconds')
    spec = TOOLS[request.operation]
    keys = set(request.parameters)
    if not set(spec['required']) <= keys or keys-set(spec['required'])-set(spec['optional']):
        raise ValueError('missing or unknown tool parameters')
    for name in spec.get('implicit_inputs', []):
        path = (WORKSPACE/name).resolve()
        if not path.is_relative_to((WORKSPACE/'configs').resolve()) or not path.is_file():
            raise ValueError('declared implicit input must exist in local configs')
    argv = [sys.executable, '-m', *spec['command']]
    for key, flag in (spec['required'] | spec['optional']).items():
        if key not in request.parameters:
            continue
        value = request.parameters[key]
        if not value or value.startswith('-') or '\x00' in value:
            raise ValueError('nonempty parameter value must not be a CLI flag')
        if key == 'device' and value not in {'cpu', 'cuda:0'}:
            raise ValueError('only CPU or explicitly selected GPU0 supported')
        if key in {'resume', 'assembly', 'run', 'input', 'reference', 'bundle', 'export', 'predictions', 'config', 'registry', 'protocol', 'plan', 'suite'}:
            path = Path(value)
            path = (WORKSPACE/path).resolve() if not path.is_absolute() else path.resolve()
            allowed = ([WORKSPACE/'configs', WORKSPACE/'artifacts'] if key in {'config', 'registry', 'protocol', 'plan'} else
                       [WORKSPACE/'data/processed'] if key == 'assembly' else [WORKSPACE/'artifacts']
                       if key in {'bundle', 'export', 'suite', 'resume'} else [WORKSPACE/'artifacts', WORKSPACE/'data'])
            if not any(path.is_relative_to(p.resolve()) for p in allowed) or not path.exists():
                raise ValueError('input must exist in the appropriate local data/artifact cache')
            value = str(path)
        if flag:
            argv.append(flag)
        argv.append(value)
    from minimol.research_rights import preflight
    preflight(request.operation, request.parameters)
    out = cache_destination(out, 'artifacts')
    if spec['output']:
        argv += ['--out', str(out/spec['output'])]
    return request, out, argv


def execute(request, out):
    request, root, argv = prepare(request, out)
    root.mkdir(parents=True)
    payload = request.model_dump()
    write_json(root/'request.json', payload)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(WORKSPACE/'src'), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2',
               MKL_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    runner_device = request.parameters.get('device', 'cpu') if request.operation in {'lab.carbon.run', 'cyp.train', 'rna.castillo.continue', 'rna.castillo.train', 'rna.castillo.predict', 'mixture.descriptor.refit', 'mixture.descriptor.cv', 'mixture.fullpass', 'mixture.cv', 'mixture.neural.screen', 'solv.context.cv.refit', 'solv.context.cv', 'solv.context.screen', 'solv.context.regularized', 'protein.gb1.rank.screen', 'protein.gb1.rank.confirm', 'solv.screen', 'solv.confirm', 'b3db.confirm', 'b3db.screen', 'admet.rank.train', 'admet.continuous.train', 'lipo.train', 'bbb.train', 'retro.train', 'cell.train', 'cell.parity', 'llm.pilot.classify', 'rank.assay.train', 'llm.pilot.train', 'llm.pilot.verify', 'llm.pilot.generate', 'davis.train', 'cds.reference.train', 'protein.gb1.train', 'rna.rank.train', 'rna.dev.train', 'rna.confirm.train', 'rna.masked.train', 'rna.readout.train', 'rna.grouped.train', 'rna.convergence.train', 'rna.pretrained.train'} else 'cpu'
    if runner_device == 'cuda:0':
        env['CUDA_VISIBLE_DEVICES'] = '0'
        env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    started = time.monotonic()
    timed_out = False
    with (root/'stdout.log').open('w') as stdout, (root/'stderr.log').open('w') as stderr:
        process = subprocess.Popen(argv, cwd=WORKSPACE, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            code = process.wait(timeout=request.wall_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            # Only the process group created for this invocation is terminated.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            code = 124
    report = dict(schema='minimol_research_run_v1', request_identity=digest(payload),
                  operation=request.operation, status='TIMED_OUT' if timed_out else 'SUCCEEDED' if code == 0 else 'FAILED',
                  exit_code=code, elapsed_seconds=time.monotonic()-started, wall_seconds=request.wall_seconds,
                  command=argv, cwd=str(WORKSPACE), device=runner_device, threads=2,
                  runner_sha256=sha256_file(__file__),
                  output=TOOLS[request.operation]['output'],
                  files={n: sha256_file(root/n) for n in ['request.json', 'stdout.log', 'stderr.log']},
                  scope='exit status is process execution evidence, not scientific quality or publication permission')
    write_json(root/'report.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('tools')
    for name in ['plan', 'run']:
        p = sub.add_parser(name)
        p.add_argument('request')
        p.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'tools':
            result = capabilities()
        elif args.command == 'plan':
            request, root, command = prepare(read_json(args.request), args.out)
            result = dict(request=request.model_dump(), out=str(root), command=command, executed=False)
        else:
            result = execute(read_json(args.request), args.out)
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.command == 'run' and result['status'] != 'SUCCEEDED':
            return 1
        return 0
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'research: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
