import numpy as np
import pytest
import torch

from minimol.data.normalize import LabelScaler
from minimol.training.construct_distillation import TeacherDataset, objective, teacher_loader


def test_distillation_preserves_hard_labels_masks_and_detaches_teacher():
    mu = torch.tensor([[1.,1000.,2.]],requires_grad=True)
    teacher = torch.zeros_like(mu,requires_grad=True)
    batch = {'y_raw':torch.zeros_like(mu),'y_mask':torch.tensor([[1.,0.,1.]]),'teacher_mu':teacher}
    loss = objective(mu,batch,.5)
    assert loss.item()==pytest.approx(1.5+.5*1.375)
    loss.backward()
    assert teacher.grad is None and mu.grad[0,1]==0
    assert objective(mu,batch,0).item()==pytest.approx(1.5)


def test_teacher_labels_follow_shuffled_length_groups_and_preserve_all_rows():
    ar = {'codes':np.zeros((6,200),np.uint8),'lengths':np.array([145,200,145,200,145,200]),
        'y':np.repeat(np.arange(6,dtype=np.float32)[:,None],3,axis=1),'mask':np.ones((6,3),bool)}
    ar['teacher_mu'] = ar['y']+10
    scaler = LabelScaler().fit(ar['y'],ar['mask'])
    seen = []
    for batch in teacher_loader(ar,scaler,2,11):
        torch.testing.assert_close(batch['teacher_mu'],batch['y_raw']+10)
        seen.extend(batch['y_raw'][:,0].tolist())
    assert sorted(seen)==list(range(6))
    with pytest.raises(ValueError,match='row-aligned'):
        TeacherDataset(dict(ar,teacher_mu=np.zeros((5,3))),scaler)
