# Локальный preview трёх экспертов

Это review artifact, **не опубликованный релиз** и не заявление,что три эксперта
победили конкурентов. Конфигурация `configs/research/release_preview_v1.json`
позволяет агенту собрать и проверить пять inference configurations:
Solv single/ensemble,BBB single,GB1 single/ensemble.

Сборщик `minimol.research_release_preview` копирует только проверенные tensor
weights,numeric normalization,JSON manifests и явно перечисленные model/source
Markdown documents. CSV/parquet,TRAIN features,labels,optimizer checkpoints,
контрольные pickle и неизвестные файлы в package directory не допускаются.
Verifier проверяет exact file set,hashes,symlinks и native model loading.
Все файлы preview остаются в ignored artifacts,upload/push не выполняется.

Научные статусы выводятся из pinned assessments отдельно для каждого эксперта:

- **Solv:** archived-cohort primary MAE gain;independent/SOTA claim отсутствует.
- **BBB:** primary gain не подтверждён,Brier хуже контроля.
- **GB1:** сильный HGB лучше single по ранжированию;MAE-win против него нет.

Пять configurations —это три task experts с вариантами aggregation,не пять
новых независимых моделей/биологических направлений. Указаны полные параметры
ensemble,source terms,input bounds,units и limitations. Публикационная лицензия
нашиx весов не выбрана автоматически;условия данных не заменяют этот выбор.

Preview работает с установленным закреплённым Minimol runtime и dependencies;
runtime не vendored. Переносимость каталога не означает standalone serving
или совместимость с любой версией PyTorch/RDKit. Весовые MB не равны полной RAM.

Следующий приоритет:GB1 development по ранжированию против сильных контролей,
новая независимая Solv validation при совместимых assay/units иsource review,
BBB calibration на development. Не использовать consumed tests для независимого
claim и не подменять отсутствие победы упаковкой.
