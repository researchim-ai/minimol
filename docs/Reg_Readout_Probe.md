# Frozen positional readout probe (24Nov2026)

Предпосылка — завершённая диагностика validation в
`artifacts/reg_validation_gap_v1/report.json`: исходная ExpandedReg MAE0.4085693,
Malinois0.3818242 на тех же58811validation. После одинаковой grouped cross-fit
L1 affine calibration:0.4030261 и0.3776990. Калибровка не закрывает разрыв.
Около77.4% исходного разрыва приходится на max measured activity в[0.5,2).
На maxactivity<0.5 модели близки; клетки K562/HepG2/SKNSH все отстают.
Группировка по activity использует validation targets только для диагностики,
не является доступным во время inference маршрутизатором.

Проверка информации до сжатия encoder, отдельно от продолжения обучения:

- Encoder и существующие головы ExpandedReg полностью заморожены, eval/dropoutoff.
  Исходник — та же HPO EMA1.762671M, SHA проверяется старым initialize.
- Контроль: residual MLP144→384→3 на итоговом summary.
- Кандидат: residual MLP576→96→3 на четырёх positional bins ДО combine144.
- Обе последние линейные карты нулевые: стартовые predictions неизменны.
  Число новых параметров близко:56835 vs55683; общий размер<2M.
- Только Gosai train627661, те же primary labels; auxiliary больше не используется.
  Выделение признаков FP32 один раз, в RAMGPU; train feature-файлов на диске нет.
- По16эпох, batch128, seed11, один порядок shuffle, AdamW3e-4/wd.01,
  cosine3e-4→0; rawMAE, clip1; безEMA. Full58811validation каждую эпоху.
  Матрицы признаков отличаются по ширине; это near-matched-head-size comparison,
  не точное равенство вычислений/параметров.
- Допускается сохранить step0, если новые головы ухудшают validation.
  Practical gate: bins минимум0.5% лучше исходника,1% лучше summary,
  ни одна клетка не хуже summary более1%. Это фильтр дальнейшей работы,
  не статистическое доказательство превосходства и не release.
- Реальный экспорт сохраняет весь primary+residual, forward проверяется на
  исходнойDNA против cached predictions. Динамический hook захвата bins удаляется
  после вызова; TorchScript/ONNX не проверены. Это исследовательская модель.
- Stage `artifacts/reg_readout_probe_v1` наследует фактический остаток
  `reg_validation_gap_v1`; новый бюджет0, GPU0only, hardcap900s на весь probe.
  Нет автоматического retry/reset. Нет чтения test и teacher-label training.

Интерпретация: выигрыш bins поддержал бы гипотезу потери полезной информации в
combine144. Отрицательный исход не доказывает, что ни одна cell-specific attention
архитектура не поможет; probe проверяет конкретные доступные pretrained features.
В любом случае не возвращаться к long joint training без подтверждённого основания.
