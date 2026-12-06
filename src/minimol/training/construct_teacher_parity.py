"""Explicit numerical export parity, independent of student quality selection."""
import numpy as np


def check_parity(actual,expected,y):
    a,b,y = (np.asarray(v,dtype=np.float64) for v in [actual,expected,y])
    if a.shape!=b.shape or a.shape!=y.shape or a.ndim!=2 or a.shape[1]!=3:
        raise ValueError('prediction parity shape mismatch')
    if not all(np.isfinite(v).all() for v in [a,b,y]):
        raise ValueError('prediction parity nonfinite values')
    error = np.abs(a-b)
    metric_delta = np.abs(np.abs(a-y).mean(0)-np.abs(b-y).mean(0))
    result = {'max_abs_prediction_delta':float(error.max()),'mean_abs_prediction_delta':float(error.mean()),
              'per_cell_mae_delta':metric_delta.tolist(),
              'limits':{'max_abs':.005,'mean_abs':.0005,'each_cell_mae_delta':.00001}}
    if error.max()>.005 or error.mean()>.0005 or metric_delta.max()>.00001:
        raise ValueError('checkpoint numerical export parity failed: '+str(result))
    return result
