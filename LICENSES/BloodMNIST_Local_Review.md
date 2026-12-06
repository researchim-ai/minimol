# BloodMNIST image/text pilot — local research review

Source: MedMNIST team,Yang et al.,MedMNISTv2,ScientificData2023,
https://zenodo.org/records/10519652 ,version3.0,DOI10.5281/zenodo.10519652.
BloodMNIST28RGB,bloodmnist.npz,35461855bytes,
publisherMD5:7053d0359d879ad8a5505303e11de1dc.
Pinned author metadata:
https://github.com/MedMNIST/MedMNIST/blob/805b74237fb5bd2db376fd94e50646b6a8905d9d/medmnist/info.py
Publisher declares CC-BY-4.0 for BloodMNIST:
https://creativecommons.org/licenses/by/4.0/ .
Retain MedMNIST/source-dataset citations and identify preprocessing/models as ours.
Source blood-cell dataset:Acevedo et al.,A dataset of microscopic peripheral
blood cell images for development of automatic recognition systems of blood
cells,Data in Brief2020,doi:10.1016/j.dib.2020.105474.

Only one28RGB image archive is acquired;no original donor/patient tables,
clinical outcomes,highresolution archive,external model weights or author
training code. Categories are published cell-type annotations;the text prompts
are deterministic renderings of those class names,not measured captions or
new experimental labels. Eight fixed labels are not open-vocabulary reasoning.
No disease/clinical diagnosis or laboratory-performance claim.

Official image-level train/val/test partitions are preserved except removal
of exact duplicate TRAIN images shared with evaluation/discordant TRAIN labels,
if any;source counts and changes must be reported. Donor/slide IDs are absent
from this NPZ;do not claim patient-independent or slide-independent evaluation.
Exact-pixel overlap audit does not prove absence of near-duplicates or donors.

Combined project artifact decision:LOCAL_USE pilot;data/weights remain ignored.
No publication performed;future release must include all attribution and a
separate review of source terms and scope. No clinical use.
