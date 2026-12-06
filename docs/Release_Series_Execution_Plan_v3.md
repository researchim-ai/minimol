# Первый релиз после Solv и B3DB

Актуальные machine-readable документы: configs/research/release_series_v3.json
и configs/research/bio_next_stage_v21.json. Общий source shortlist и лицензии —
в первом execution plan; предыстория B3DB — во втором. Публикация не выполнена.

## Что теперь есть

**Solv:** собственный381 634parameter stereoMPNN, три seed, фиксированный
ансамбль1 144 902parameters, переносимые single/ensemble packages.
Single MAE0.76433 противmatched ExtraTrees0.87120,парный95%CI разницы
[-0.15138,-0.06684];ensembleMAE0.73591. Это выигрыш на архивном consumed
test, не independent-study/SOTA. Исправлен development connectivity overlap;
все новые модели/контроли получили одинаковый TRAIN4 876строк.
См. [Solv candidates](Solv_Compact_Candidates_v1.md).

**BBB:** собственная1.175Mмодель и fixed3seedensemble;singleAUROC0.82993
противExtraTrees0.81382,CI включает0,Brier хуже. Scoped candidate, superiority
не подтверждена. Chemistry holdout consumed,author external reserved.
См. [B3DB candidates](B3DB_Compact_Candidates_v1.md).

**GB1:** существующие узкие модели19 073parameters;следующий приоритет —
завершить per-assay evidence, matched controls и чистый переносимый пакет.
Ни registry count, ни наличие weights не означают готовый публичный релиз.

## Следующая исполняемая очередь

1. GB1: перечитать точный assay/license review и source pins, установить
   допустимый release scope. Проверить сильные matched references без test HPO,
   одинаковые измеренные данные/splits,полный размер single/ensemble.
   Упаковать inference, isolated parity и CPU/RAM/dependencies profile.
2. Собрать release-preview manifest трёх экспертов с task/units/input bounds,
   source attribution, rights obligations и limitations. Solv допускает scoped
   archived-cohort gain claim;BBB не получает superiority claim;GB1 не становится
   универсальной protein model. Не публиковать raw/weights автоматически.
3. Solv fresh evidence: сопоставимый measured logS источник после rights/assay/
   connectivity/scaffold overlap audit. Закрепить cohort и primary до оценки;
   pH/temperature/units не считать взаимозаменяемыми. Не использовать уже
   просмотренный archive как новый independent test.
4. BBB: validation-only recipe для calibration/Brier, отдельная eligibility
   external175; не тюнить по471consumed labels. Auxiliary logBB требует сильных
   regression controls и отдельного acceptance,пока не headline model.
5. Следующая волна — шесть reviewed CYP endpoints,BloodMNIST,Retro/PaRoutes.
   Их наличие в каталоге не считается готовой model series. Широкие bioLLM/VLM
   требуют своих measured evaluations. Actor/REINFORCE не нужен.

Операционные gates сохраняются:15неуточнённых TDC notices не разрешены для новых
стандартных fits; LOCAL_USE не является лицензией. Source-specific права и
публичные claims проверяются отдельно. Solv/B3DB screens до8fits/30minGPU0,
третийseed47 без изменения architecture selection; только эти два screen tools
допускают runner budget до1800секунд,остальные300.
