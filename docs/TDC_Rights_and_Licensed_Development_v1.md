# Endpoint rights gate и продолжение на явно лицензированных CYP-наборах

4 декабря2026 завершена проверка опубликованных условий всех22TDC ADMET-наборов.
Результат:**7явных dataset declarations,15неоднозначных notices**.
Для AqSolDB дополнительно подтверждён CC0-1.0 в авторском Dataverse metadata;
для шести CYP —явный CC BY4.0 на publisher-странице TDC.
Разбор,ссылки и границы:[source review](../LICENSES/TDC_ADMET_Endpoint_Review_v1.md).

`LOCAL_USE` не является разрешением правообладателя. Прошлые научные результаты
сохранены,но blanket-подтверждение прав на весь архив было недостаточным.
Отсутствие однозначного подтверждения не приравнивается к доказательству нарушения.

## Реализованная проверка

Новый `research_rights.py` проверяет endpoint-specific policy до запуска
подпроцесса для стандартных agent fitting operations. Для новых fits15неоднозначных
наборов возвращается REVIEW_REQUIRED. Это касается,в частности,BBB,Lipo и
Microsome;Solubility разрешён по проверенным declarations.

Проверка проходит по ограниченному графу JSON metadata,включая nested source locks,
assembly,protocol и source manifest. Проверяются evidence hashes и dataset bindings;
входные CSV/parquet/weights не открываются для проверки прав. Старый source lock
с LOCAL_USE не заменяет новую проверку. Неизвестный TDC source отклоняется.

Hook добавлен в `minimol.research` и Hub baseline/neural/compare entry points.
Hub catalogv19 помечает15TDC entries REVIEW_REQUIRED,семь сохраняют локальную
доступность по явным условиям. Старые catalog versions и numerical modules
не перезаписаны. Обновлена umbrella запись LICENSES/data_registry.csv.

Это metadata guard стандартных entry points,не security sandbox:исторические
прямые numerical CLI и произвольный Python остаются вне этого механизма.
Научный агент должен пользоваться текущими проверенными routes. Inference на
ранее созданных локальных весах не равен новому разрешению публичного релиза.
Другие источники биопроекта этим TDC-specific audit автоматически не лицензированы.

Операции агента:`rights.audit` и `rights.check`.
Канонический отчёт:`artifacts/tdc_rights_review_v1/audit_agent_run/rights.json`.
При missing/changed evidence проверка известных TDC sources закрывается до
нового review;нет blanket fallback по слову public или лицензии кода.

## Что сделано дальше

На шести CYP-наборах с явными publisher data licenses выполнено по одному
фиксированному CPU logistic baseline,seed11,C1/liblinear,без поиска гиперпараметров.
2060learned coefficients каждый:Morgan1024+явный assay-context hash encoding.
Новые source locks и assemblies связаны с catalogv19 и проверены rights gate.
Это наследуемый frozen Hub development pipeline,не новые tiny neural architectures.

Development primary metrics:

- CYP2C9-substrate:average precision0.503835.
- CYP2C9-Veith:average precision0.723931.
- CYP2D6-substrate:average precision0.431474.
- CYP2D6-Veith:average precision0.516851.
- CYP3A4-substrate:AUROC0.725000.
- CYP3A4-Veith:average precision0.779977.

PR-AUC здесь реализован как sklearn average_precision_score,не trapezoidal
интеграл PR-кривой. Исходный test не оценивался. Assemblies строились из
исторических processed snapshots и имеют собственное development-разбиение;
подготовка могла инспектировать source outcomes. Это не слепая независимая
проверка или официальный leaderboard. Baseline comparison CI относится к
Brier loss против константы,а не к доказанному primary-AP превосходству.
Калибровка и подбор кандидата по test не выполнялись.

Все шесть моделей доступны через существующий `model.predict`;два public
SMILES на route проверены. Выход probabilities не объявляется калиброванным
биологическим риском. Доверенные локально созданные joblib models сохраняют
прежний Hub runtime;это не новые переносимые neural packages и не авторизация
загрузки чужих pickle/joblib.

Артефакты:`artifacts/tdc_licensed_baselines_v1/{predeclaration,summary}.json`,
`data/{raw,processed}/tdc_licensed_baselines_v1/`. Всё в игнорируемых кэшах.
Нет публикации,commit/push или рассылки запросов правообладателям.

## Оставшаяся работа

Канонический счёт остаётся**4из22**,ещё18не закрыты:шесть development fits не
выдаются за новые независимые test-проверки. Для7явных declarations можно
продолжать обучение по текущим условиям;релиз производных материалов отдельно.
Для15неоднозначных notices нужно уточнить правовую цепочку конкретных данных
или выбрать другой источник с явными условиями. Одна лишь новая тренировка
не решает эту неопределённость.

Далее:отдельный binary AUROC/AUPRC training/assessment contract и frozen
canonical development/test protocol для разрешённых CYP endpoints;разбор
производных прав выбранных моделей;source-specific review других доменов проекта.
