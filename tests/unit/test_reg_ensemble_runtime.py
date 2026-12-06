import pytest
import torch
from torch import nn

from minimol.reg_ensemble_runtime import encode_sequences, predict_sequences


def test_inference_encoding_has_no_fake_labels_and_preserves_n_and_actual_lengths():
    x,mask = encode_sequences([' acgtn ','T'*200])
    assert x.shape==(2,5,200) and mask.sum(1).tolist()==[5,200]
    assert x[0,4,4]==1 and x[0,:,5:].sum()==0
    with pytest.raises(ValueError,match='no truncation'):
        encode_sequences(['A'*201])
    with pytest.raises(ValueError,match='ACGTN'):
        encode_sequences(['AUG'])


def test_runtime_is_ordered_and_batch_independent_for_the_same_encoded_inputs():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(1.))

        def forward(self,x,pad_mask=None):
            assert x.shape[-1]==200
            values = x.sum((1,2))*self.weight
            return values[:,None].expand(-1,3)

    model = Model().eval()
    rows = ['A','ACGTN','G'*200]
    assert predict_sequences(model,rows,1)==predict_sequences(model,rows,3)
    assert [row[0] for row in predict_sequences(model,rows)]==[1.,5.,200.]
