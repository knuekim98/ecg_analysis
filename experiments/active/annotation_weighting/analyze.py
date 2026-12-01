import argparse
import ast
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from ecg.beat.audit_study import audit
from ecg.beat.analysis import load_exports,binary_scores
from ecg.beat.cache import ROOT,CLASSES
from ecg.beat.summarize_study import checkpoint_stem
from experiments.active.annotation_weighting.model import MODEL_NAMES,KEYS
from experiments.reference.annotation_audit.features import confidence_values

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint-dir',type=Path,required=True)
    folder=parser.parse_args().checkpoint_dir.resolve();audit(folder,'confidence')
    data=ROOT/'data/ptb-xl/1.0.3'
    metadata,_,_,frames,_=load_exports(folder,data,dict(zip(KEYS,[checkpoint_stem(n,'confidence') for n in MODEL_NAMES])),validation_fold=8)
    statements=pd.read_csv(data/'scp_statements.csv',index_col=0)
    mapping=statements.loc[statements.diagnostic.eq(1),'diagnostic_class'].dropna().to_dict()
    reference=frames['control'];ids=reference.index;y=reference[['true_'+c for c in CLASSES]].to_numpy()
    confidence=np.asarray([confidence_values(ast.literal_eval(s),mapping) for s in metadata.loc[ids,'scp_codes']])
    rows=[]
    for k,c in enumerate(CLASSES):
        for group,pos in [('unknown',confidence[:,k]==0),('low',(confidence[:,k]>0)&(confidence[:,k]<80)),('high',confidence[:,k]>=80)]:
            keep=pos|(y[:,k]==0)
            for name,frame in frames.items():
                values=binary_scores(y[keep,k],frame['p_'+c].to_numpy()[keep])
                rows.append(dict(model=name,superclass=c,positive_confidence=group,small_support=int(pos.sum())<20,**values))
    pd.DataFrame(rows).to_csv(ROOT/'outputs/active/annotation_weighting'/folder.name/'confidence_slices.csv',index=False)
