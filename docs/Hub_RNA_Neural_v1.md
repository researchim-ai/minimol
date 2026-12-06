# RNA-коннектор и компактная AMES-модель

Реализованы два следующих направления Data Hub: воспроизводимое получение
RNA/5′UTR-данных и короткое обучение собственной молекулярной сети. Каталог
`sources_v3.json` содержит34источника, `model_series_v3.json` —16записей,
включая плановые. Старые версии и результаты сохранены. Данные и веса локальные;
публикация не выполнялась. Интерфейс: `PYTHONPATH=src .venv/bin/python -m minimol.hub`.

## RNA: измеренная загрузка рибосом

[Sample et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC7100133/),
GSE114002/GSM3130436: одна повторность unmodified-U/eGFP в HEK293.
Коннектор скачивает отдельный CSV.gz32МБ по официальному FTP, проверяет
фиксированный размер и полный SHA256. При изменении upstream отказывает,
частичный файл удаляет. Общий архив431МБ не нужен.

Первичная таблица351575строк; после заранее заданного QC245504.
Требуются total>=100, конечный rl в[0,11] и точный формат
50ACGT+ATGGGCGAA. Вход — первые50случайных upstream-позиций;
последние9CDS-позиций проверяются и исключаются из входа. Сохраняются
chemistry, CDS-контекст, клетка, исходный алфавит и единицы.
Это RNA в ACGT-написании, без RC-инвариантности или объединения химий/повторностей.
Метка rl — экспериментально рассчитанная mean ribosome load.

Разбиение — собственный hash80/10/10 по точной направленной50nt-последовательности,
seed11. Оно не реконструирует read-count-ranked evaluation авторов и не
гарантирует разделение близких последовательностей. QC видит исходные метки;
это не «никем не просмотренный» holdout. Test по умолчанию не материализуется.
Train196526, validation24522; ещё24456зарезервированы под будущую явную оценку.
Конфликтов и точных дубликатов в прошедшей QC таблице не обнаружено.

На всём подготовленном train обучен фиксированный Ridge: позиционные признаки
и частоты3/4меров, всего521параметр. Validation: MAE0.724677,
RMSE0.971264, Spearman0.693837, sklearn R²0.453934. MAE константы1.040772:
снижение ошибки30.37%. Это стартовый baseline, не победа над Optimus5Prime.
R² здесь — коэффициент детерминации, не squared Pearson correlation из статьи.

Сборка `data/processed/hub_rna_v1/egfp_unmod_rep2`, отчёт и сохранённый
predictor `artifacts/hub_rna_v1/egfp_unmod_rep2/report.json`.
Recipe `configs/hub/recipes/sample2019_egfp_unmod_rep2_v1.json` фиксирует
байты источника, код подготовки, seed и QC. Тестовый раздел не читается при fit.

Выполнение из чистого локального кеша, с новыми выходными путями:

```bash
PYTHONPATH=src .venv/bin/python -m minimol.hub fetch geo.sample2019_egfp_unmod_rep2 \
  --out data/raw/hub_rna_v1
PYTHONPATH=src .venv/bin/python -m minimol.hub build \
  --recipe configs/hub/recipes/sample2019_egfp_unmod_rep2_v1.json \
  --out data/processed/rna_rebuild
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python -m minimol.hub rna-baseline \
  data/processed/rna_rebuild --out artifacts/rna_rebuild
```

Recipe ожидает payload по исходному относительному пути
`data/raw/hub_rna_v1/GSM3130436_egfp_unmod_2.csv.gz`. Если скачали по другому
пути, скопируйте проверенный файл в ожидаемый кеш либо создайте новый lock и
recipe командами `lock --payload ...` и `recipe`. Каждый build/predict
проверяет SHA256; существующие выходы не перезаписываются.

`predict RUN --input INPUT.jsonl --out artifacts/NEW.json` автоматически
выбирает RNA-runtime. Вход: `{"sequence":"ровно50ACGT"}`; контекст модели
фиксирован, переданные иные assay/chemistry/cell/CDS отклоняются. Он не
предсказывает произвольные полные транскрипты и модифицированную RNA.
RNA selection-env и сравнение через старый DNA-edit runtime пока отключены
с явной ошибкой; `profile`, `verify` и `baseline` поддерживают эту сборку.

[GEO terms](https://www.ncbi.nlm.nih.gov/geo/info/disclaimer.html) разрешают
использование со стороны NCBI, но содержат оговорку о правах submitter.
Решение LOCAL_USE, не CC0 и не разрешение коммерческого релиза весов.
Атрибуция: `LICENSES/Sample2019_GEO_Attribution.md`. GPL-код авторов не импортирован.

## AMES: собственная сеть561153параметра

Один фиксированный CPU-пилот: MorganR2/1024 + существующий assay-контекст,
MLP2059→256→128→1, LayerNorm/SiLU/dropout0.2; AdamW lr0.001/wd0.01,
BCEWithLogits, batch128, seed11. Train5076/validation726, те же218validation
scaffold-групп и та же assembly, что у сохранённой LogReg. Без teachers,
псевдометок, test и перебора конфигураций. Feature-код старых моделей сохранён.

Бюджет до40эпох/120секCPU; patience8 после минимум10эпох.
В этом запуске10полных эпох, лучшая —1; дальше сеть переобучается.
Запуск вместе с подготовкой и1000парными bootstrap-выборками
занял около3сек. Частичная эпоха не допускается к отбору;
при исчерпании бюджета статус INCOMPLETE. `last.pt` — диагностический
checkpoint, автоматическое продолжение с него не поддерживается.

- AUROC: **0.851402**, LogReg0.789584; разница+0.061818.
- AUPRC: **0.897041**, LogReg0.841711.
- Brier: **0.177110**, LogReg0.195570; уменьшение9.44%.

Описательный парный scaffold-bootstrap для разницы AUROC:
[+0.037526,+0.085624]. Для разницы Brier:[−0.037216,+0.001393],
интервал пересекает0. Это development после выбора эпохи, не независимая
проверка превосходства. Один seed не подтверждает устойчивость.
Несколько технических повторов того же seed при оформлении runtime дали те
же метрики; они не считаются независимыми экспериментами.

Канонический запуск: `artifacts/hub_neural_v1/ames_pinned/report.json`,
веса `model.pt`, history и validation_predictions.parquet. Предварительные
`ames`/`ames_final` сохранены, но не включены в registry: runtime впоследствии
получил уточнённые отчёты. Runtime проверяет SHA весов и feature/trainer-кода.
Reload-parity проверена; результат — некалиброванная вероятность Ames endpoint.

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv/bin/python -m minimol.hub neural data/processed/minimol_hub_v2/ames \
  --reference artifacts/hub_expansion_v2/ames_comparison/linear \
  --out artifacts/ames_new_pilot --seconds 120 --max-epochs 40
```

Ни GPU, ни существующая Reg-задача для этих пилотов не использовались.
Срок в20минут — верхняя граница API, а не назначение долгого запуска.

## Следующие шаги с ограниченным бюджетом

1. Зафиксировать AMES-конфигурацию; проверить seeds11/29/47 без изменения
   гиперпараметров, не выдавая уже выполненный11за новую независимую проверку.
   Проверить стабильность раннего пика и калибровку без обращения к test.
   До test восстановить и подтвердить происхождение официального разбиения;
   не подменять official test собственным scaffold holdout.
2. RNA: после baseline — одна маленькая направленная позиционная CNN,
   short CPU/GPU timing first, один фиксированный бюджет. Сравнить MAE/RMSE,
   rank и затраты на тех же разделах. Вторая повторность годится для проверки
   воспроизводимости, но её точные sequence-overlaps с train надо исключить
   перед заявлением о независимой оценке. Никакого автоматического смешивания.
3. RNA-env: отдельный RNA domain/context без DNA-edit/RC предположений,
   измеренный пул и скрытые исходы, train-only policy fitting. После этого —
   обучение policy; текущий baseline сам по себе не означает готовую RL/LLM.
4. Следующие источники/задачи добавлять отдельными reviewed recipe,
   с единицами, assay/target-контекстом и собственными baseline. Сохранять
   LOCAL_USE/review gates. Полный каталог интернета и доказательство SOTA
   этими двумя вертикальными срезами не заявляются.

Проверка реализации:37тестов пройдены, Ruff PASS. На реальных файлах проверены
CLI list/models/verify/profile и prediction обоих новых моделей, все SHA256
моделей/сборок и inference четырёх прежних AMES/EGFR baseline. GEO-коннектор
повторно скачал файл с тем же полным SHA256. Проверен gitignore для raw,
prepared, весов и протокола тестов. Итоговый локальный receipt:
`artifacts/hub_rna_neural_v1/status.json`; тесты:
`artifacts/hub_rna_neural_v1/tests.xml`. Известное предупреждение Starlette
об устаревании httpx в testclient не влияет на пройденные HTTP-проверки.
