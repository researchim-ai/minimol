"""Outcome-blind composition/overlap audit; never select solubility columns."""

import argparse
import hashlib

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors

from minimol.hub.core import WORKSPACE, cache_destination, read_json, write_json
from minimol.research_b3db_data import structure
from minimol.research_bigsol_data import doi
from minimol.research_bigsol_source import verify as bigsol_verify
from minimol.research_mixture_source import FILE, verify
from minimol.tracking import sha256_file

COLUMNS=['SMILES_Solute','Temperature_K','SMILES_Solvent1','SMILES_Solvent2',
         'Fraction_Solvent1','Fraction_Solvent2','Fraction_Type','Source','IsPureSolventEndpoint']


def family(info):
    return 'scaffold:'+info[1] if info[1] else 'connectivity:'+info[2]


def composition(s1,s2,f1,f2,basis):
    a,b=structure(s1),structure(s2)
    if not a or not b or max(a[3],b[3])>256:
        raise ValueError('invalid component structure')
    try:
        w1,w2=float(f1),float(f2)
    except (ValueError,TypeError) as error:
        raise ValueError('invalid fractions') from error
    if not np.isfinite([w1,w2]).all() or min(w1,w2)<0 or max(w1,w2)>1 or abs(w1+w2-1)>1e-6:
        raise ValueError('fractions must be finite,in[0,1],sumto1')
    if basis=='mass':
        n1=w1/Descriptors.MolWt(Chem.MolFromSmiles(a[0]))
        n2=w2/Descriptors.MolWt(Chem.MolFromSmiles(b[0]))
        x=n1/(n1+n2)
    elif basis=='mole':
        x=w1/(w1+w2)
    else:
        raise ValueError('explicit mass/mole basis required')
    if a[0]==b[0]:
        # Same chemical twice is a pure solvent regardless of the recorded fraction.
        return a[0],b[0],1.,True
    if a[0]>b[0]:
        a,b,x=b,a,1-x
    return a[0],b[0],float(x),bool(x<=1e-8 or x>=1-1e-8)


def audit(config,out):
    c=read_json(config)
    if c['schema']!='minimol_mixture_overlap_config_v1':
        raise ValueError('mixture audit config required')
    for name,digest in c['pins'].items():
        if sha256_file(WORKSPACE/name)!=digest:
            raise ValueError('audit dependency changed')
    raw,source=verify(c['source'])
    bigroot,_=bigsol_verify(c['bigsol_source'])
    # Deliberately excludes all four outcome columns in the physical CSV.
    frame=pd.read_csv(raw/FILE,usecols=COLUMNS,dtype=str,keep_default_na=False)
    big=pd.read_csv(bigroot/'BigSolDBv2.2.csv',usecols=['SMILES_Solute','SMILES_Solvent','Source'],dtype=str,keep_default_na=False)
    smiles=set(frame.SMILES_Solute)|set(frame.SMILES_Solvent1)|set(frame.SMILES_Solvent2)|set(big.SMILES_Solute)|set(big.SMILES_Solvent)
    with rdBase.BlockLogs():
        structures={s:structure(s) for s in smiles}
    oldsolutes={structures[s][0] for s in big.SMILES_Solute if structures[s]}
    oldfamilies={family(structures[s]) for s in big.SMILES_Solute if structures[s]}
    oldpublications=set(big.Source.map(doi))
    kept,excluded=[],[]
    with rdBase.BlockLogs():
        for i,row in enumerate(frame.to_dict('records')):
            solute=structures[row['SMILES_Solute']]
            reason=None
            if not solute or solute[3]>256:
                reason='invalid_or_overbound_solute'
            try:
                a,b,x,pure=composition(row['SMILES_Solvent1'],row['SMILES_Solvent2'],row['Fraction_Solvent1'],row['Fraction_Solvent2'],row['Fraction_Type'])
                t=float(row['Temperature_K'])
                if not np.isfinite(t) or not 200<=t<=500:
                    raise ValueError('unsupported temperature')
                flag=row['IsPureSolventEndpoint'].strip().lower()
                if flag not in {'true','false','1','0','yes','no'}:
                    raise ValueError('unknown endpoint flag')
                if (flag in {'true','1','yes'})!=pure:
                    raise ValueError('endpoint flag inconsistent with composition')
            except (ValueError,TypeError):
                reason=reason or 'invalid_composition_temperature_or_endpoint_flag'
            if reason:
                excluded.append(dict(source_row=i,reason=reason))
                continue
            publication=doi(row['Source'])
            if not publication or not publication.startswith('10.'):
                excluded.append(dict(source_row=i,reason='missing_or_unresolved_publication_doi'))
                continue
            kept.append(dict(source_row=i,record_id=hashlib.sha256((source['sha256']+':'+str(i)).encode()).hexdigest(),
                solute_smiles=solute[0],family_id=family(solute),solvent_a_smiles=a,solvent_b_smiles=b,
                solvent_a_mole_fraction=x,input_fraction_type=row['Fraction_Type'],temperature_K=t,publication_id=publication,
                pure_endpoint=pure,solute_in_bigsol=solute[0] in oldsolutes,family_in_bigsol=family(solute) in oldfamilies,
                publication_in_bigsol=publication in oldpublications))
    accepted=pd.DataFrame(kept)
    if accepted.empty:
        raise ValueError('no structurally eligible mixture rows')
    novel=accepted.loc[~accepted.family_in_bigsol & ~accepted.publication_in_bigsol]
    pure=accepted.loc[accepted.pure_endpoint]
    out=cache_destination(out,'artifacts')
    out.mkdir(parents=True)
    accepted.to_parquet(out/'metadata.parquet',index=False)
    pd.DataFrame(excluded,columns=['source_row','reason']).to_parquet(out/'excluded.parquet',index=False)
    write_json(out/'protocol.json',c)
    result=dict(schema='minimol_mixture_overlap_audit_v1',status='METADATA_AUDITED_NO_OUTCOMES_DECODED',
        rows=len(frame),eligible_metadata_rows=len(accepted),excluded_metadata_rows=len(excluded),
        fraction_types=frame.Fraction_Type.value_counts().to_dict(),pure_endpoint_rows=len(pure),
        binary_mixture_rows=int((~accepted.pure_endpoint).sum()),solutes=accepted.solute_smiles.nunique(),
        publications=accepted.publication_id.nunique(),solute_overlap_rows=int(accepted.solute_in_bigsol.sum()),
        family_overlap_rows=int(accepted.family_in_bigsol.sum()),publication_overlap_rows=int(accepted.publication_in_bigsol.sum()),
        family_and_publication_novel_rows=len(novel),family_and_publication_novel_solutes=novel.solute_smiles.nunique(),
        novel_pure_endpoint_rows=int(novel.pure_endpoint.sum()),primary_confirmation_ready=False,
        no_go_reason='No per-record verified stable equilibrium solid-phase metadata;binary mixtures outside existing single-solvent model input contract.',
        all_bigsol_raw_used_for_conservative_overlap=True,outcome_columns_selected=[],outcomes_decoded=False,
        raw_file_contains_outcomes=True,phase_verification_inferred=False,automatic_training=False,automatic_publication=False,
        files={p.name:sha256_file(p) for p in out.iterdir()})
    write_json(out/'report.json',result)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('config')
    p.add_argument('--out',required=True)
    args=p.parse_args(argv)
    audit(args.config,args.out)


if __name__=='__main__':
    main()
