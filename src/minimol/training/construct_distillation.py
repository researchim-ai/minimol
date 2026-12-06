"""Train-only own-ensemble supervision; no teacher weights in the exported model."""
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from minimol.training.reg_array_data import ArrayRegDataset
from minimol.training.reg_length_batches import RegLengthBatchSampler


class TeacherDataset(ArrayRegDataset):
    def __init__(self,arrays,scaler):
        super().__init__(arrays,scaler)
        teacher = np.asarray(arrays['teacher_mu'])
        if teacher.shape!=np.asarray(arrays['y']).shape or not np.isfinite(teacher).all():
            raise ValueError('finite row-aligned train teacher predictions required')

    def collate(self,indices):
        batch = super().collate(indices)
        batch['teacher_mu'] = torch.tensor(np.asarray(self.arrays['teacher_mu'][indices]),dtype=torch.float32)
        batch['full_length_batch'] = bool(batch['pad_mask'].all())
        return batch


def teacher_loader(arrays,scaler,batch_size,seed):
    dataset = TeacherDataset(arrays,scaler)
    generator = torch.Generator().manual_seed(seed)
    sampler = RegLengthBatchSampler(arrays['lengths'],batch_size,generator=generator)
    return DataLoader(dataset,batch_sampler=sampler,generator=generator,collate_fn=dataset.collate)


def objective(mu,batch,weight):
    if weight<0:
        raise ValueError('nonnegative distillation weight required')
    mask = batch['y_mask'].float()
    denominator = mask.sum().clamp(min=1)
    supervised = ((mu.float()-batch['y_raw']).abs()*mask).sum()/denominator
    teacher = batch['teacher_mu'].detach().float()
    auxiliary = (F.smooth_l1_loss(mu.float(),teacher,beta=.25,reduction='none')*mask).sum()/denominator
    return supervised+weight*auxiliary
