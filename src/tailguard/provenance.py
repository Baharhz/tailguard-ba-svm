"""Source fingerprints and feature use of fitted calibration members."""
from pathlib import Path
import hashlib
import numpy as np

def source_hashes():
    root=Path(__file__).resolve().parent
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob('*.py'))}

def ensemble_masks(classifier, prediction_mask, n_features):
    columns=np.flatnonzero(prediction_mask)
    masks=[]
    for member in classifier.calibrated_classifiers_:
        pipeline=member.estimator
        if 'select' in pipeline.named_steps:
            active=pipeline.named_steps['select'].get_support()
        elif hasattr(pipeline.named_steps['clf'],'coef_'):
            active=np.any(np.abs(pipeline.named_steps['clf'].coef_)>1e-8,axis=0)
        else:
            active=np.ones(len(columns),dtype=bool)
        if len(active)!=len(columns):
            raise ValueError('Member feature dimensions disagree with prediction mask')
        mask=np.zeros(n_features,dtype=bool)
        mask[columns]=active
        masks.append(mask)
    if not masks:
        raise ValueError('No fitted calibration members')
    return masks
