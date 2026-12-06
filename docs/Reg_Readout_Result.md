# Результат refinement readout: 24Nov2026

Новый лучший собственный test-результат: MAE **0.3611443531** при **1 819 506**
параметрах. Зафиксированная исходная HPO-модель:0.3706455420;
PublishedMalinois:0.3454403068 при4 107 183параметрах.
Все значения — raw activity MAE на одних62582 public test строках, трёх клетках.

Изменение: frozen ExpandedReg encoder/исходные головы + residualMLP144→384→3,
56 835новых параметров, нулевая инициализация выходной карты. Дообучается только
новая голова на Gosai train627661, rawMAE,16epochs,AdamW3e-4/wd.01/cosine,batch128.
Никаких новых lentiMPRA labels в этой модели. Источник — фиксированная HPO EMA,
исходные веса encoder не изменены.

Снижение test MAE против фиксированного источника: **2.5634%**, все3клетки лучше.
K562:0.3803875→0.3706998; HepG2:0.3465429→0.3383171;
SK-N-SH:0.3850063→0.3744162.
Locus-group bootstrap95%CI разности candidate-source MAE:[-0.01118,-0.00790],
описательная оценка на ранее изучавшемся публичном test, не независимый release.
Закрыто37.7% прежнего разрыва сMalinois; всё ещё требуется4.35% снижения нашей
ошибки для равенства. Мы меньшеMalinois в2.257раза, но пока уступаем по качеству.

Validation seed11:0.4005653134; seed23:0.4007577883; источник0.4085692769.
Это два seed новой головы/порядка batches при ОДНОМ общем encoder,
не два независимых полных обучения encoder. Test прошёл только заранее выбранный
seed11; seed23 на test не оценивался. Validation использовалась неоднократно.

Первичная гипотеза positional bottleneck НЕ подтвердилась:576-bin residual
MAE0.4013172 хуже summary144 residual0.4005653. Поэтому исходный probe-report
правильно остаётся NO_GO для positional hypothesis. Полезная summary-голова
была вторичным результатом контрольной ветви, затем отдельно подтверждена.

Модель: `artifacts/reg_readout_probe_v1/summary/candidate.pt`.
SHA256:`469dbdf1782d2c2d1874272786487bf34b9ea2c7264a078e50b7598be66f5105`.
Подробная нормализованная сводка:`artifacts/reg_readout_evidence_v1/report.json`.
Исходные immutable reports:`reg_validation_gap_v1`, `reg_readout_probe_v1`,
`reg_readout_confirmation_v1`; их receipts проверены.

В старом helper paired_summary поля brier/minimol_brier внутри paired_vs_malinois
исторически названы под Brier; здесь туда переданы MAE. Численные CI корректны
для переданного MAE, но использовать названия как Brier нельзя. Новая сводка
явно нормализует units/названия без изменения immutable parent reports.
Новая вероятностная калибровка/оценка Brier для этой модели не проводилась.

Загрузка исследовательской модели:

```python
from minimol.models.reg_expanded import ExpandedReg
from minimol.training.reg_readout_probe import ResidualReadout
from minimol.training.checkpoint import load_checkpoint

model = ResidualReadout(ExpandedReg(), 'summary').eval()
load_checkpoint('artifacts/reg_readout_probe_v1/summary/candidate.pt', model)
# model(x, pad_mask) -> mu, scale; mu: raw log2FC, order K562/HepG2/SK-N-SH.
```

GPU0 only, новый бюджет0: все три стадии наследовали остаток завершённого F1,
после них3411.7793s. Feature cache был только вGPU RAM; на диск train features
не сохранялись. Данные и checkpoint остаются ignored LOCAL_USE, не опубликованы.
Новые обучения после этого сравнения не запускались.
