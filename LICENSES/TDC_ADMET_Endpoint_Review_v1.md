# TDC ADMET: разрешения по endpoint, проверка 4 декабря2026

Общая пометка `LOCAL_USE` была внутренней политикой проекта,не лицензией или
разрешением правообладателя. Лицензия MIT на код TDC не устанавливает права на
все входящие таблицы. Прежняя blanket-пометка не давала достаточных оснований
утверждать,что права на обучение по всем22источникам подтверждены.

Проверены первичные publisher-страницы
[TDC ADME](https://tdcommons.ai/single_pred_tasks/adme/) и
[TDC Toxicity](https://tdcommons.ai/single_pred_tasks/tox/),условия
[CC BY4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en),авторский
[AqSolDB Dataverse deposit](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/OVHAW8)
через его публичный API metadata и авторский
[репозиторий](https://github.com/mcsorkun/AqSolDB).

## Результат review

**AqSolDB:**author deposit version1.0 явно указывает CC0-1.0;публичные API metadata
сохранены с hash. TDC для этого dataset отдельно явно указывает CC BY4.0.
Локальное обучение допускается по опубликованным условиям;сохраняем научную
атрибуцию авторам и TDC,ссылку на условия и описание преобразований.
Не объявляем весь TDC-архив CC0 на основании одного его источника.

**Шесть CYP endpoints:**на publisher-странице TDC явная лицензия данных CC BY4.0
без одновременно указанной неопределённости:

- cyp2c9_veith,cyp2d6_veith,cyp3a4_veith;
- cyp2c9_substrate_carbonmangels,cyp2d6_substrate_carbonmangels,
  cyp3a4_substrate_carbonmangels.

По этим явным dataset declarations локальное обучение разрешено операционной
политикой проекта при соблюдении attribution. Это уровень publisher declaration,
отдельный от проверки авторского депозитария AqSolDB. Scope upstream источников
и условия конкретного публичного релиза производных материалов остаются review.

**Остальные15endpoints:**страницы одновременно содержат неопределённое указание
лицензии и CC BY-ссылку. Этого недостаточно для однозначного blanket-разрешения:
ames,bbb_martins,bioavailability_ma,caco2_wang,clearance_hepatocyte_az,
clearance_microsome_az,dili,half_life_obach,herg,hia_hou,ld50_zhu,
lipophilicity_astrazeneca,pgp_broccatelli,ppbr_az,vdss_lombardo.
Новые стандартные агентские training-запуски по ним требуют уточнения условий.
Это operational hold,не утверждение о юридическом запрете или прошлом нарушении.

Для Lipo/clearance TDC ссылается в том числе на
[ChEMBL3301361](https://doi.org/10.6019/chembl3301361).
[ChEMBL](https://chembl.gitbook.io/chembl-interface-documentation/about) публикует
данные на CC BY-SA3.0;это кандидат для устранения неопределённости через привязку
точных строк/исследований. Нельзя автоматически распространить лицензию одного
документа на весь состав нашего TDC-cache или проигнорировать ShareAlike.
BBB также требует отдельной проверки исходных условий,а не ссылки на MIT-код.

## Привязка доказательств

Машиночитаемая политика:`configs/rights/tdc_admet_v1.json`.
Она содержит22endpoint,уровни доказательств,разрешённое действие,URLs,
hashes сохранённых terms metadata и bindings существующих dataset metadata.
Snapshots находятся только в игнорируемом
`artifacts/tdc_rights_review_v1/evidence`;полные страницы не добавлены в Git.

Получены только публичные metadata/условия,новые экспериментальные таблицы и
внешние веса не скачивались. Dataverse metadata архивного file ID вернул label
admet_group.zip и текущий ID12995291:это не license grant и не подтверждение
побайтного совпадения удалённого архива с локальным. Локальный archive SHA
сохранён в политике;исходники не заменялись.

Публикация данных,весов и коммерческая эксплуатация не выводятся из одной
внутренней пометки. Конкретный release должен сохранить применимые attribution,
условия адаптаций,состав источников и source-level ограничения. Проверка не
является универсальной юридической гарантией и не решает все вопросы третьих лиц.
