# ExpandedReg: контролируемый подбор гиперпараметров

23Nov2026. Пользователь предложил обучить лучшую архитектуру с другими гиперами.
Это обоснованный следующий этап: один неудачный рецепт не определяет потолок
архитектуры. ExpandedReg1762671parameters остаётся лучшей: full validation
0.409193596, known public test0.37061601. Malinois test0.34544031. Более поздние
Basset-варианты и изменение LR не улучшили этот результат.

## Сопоставимые варианты

Исторический контроль: исходный ExpandedReg,seed11,16epochs/patience5,batch128,
rawMAE,AdamW,LR новых блоков3e-4,унаследованных3e-5(multiplier.1),wd.01,EMA.999.
Три заранее фиксированных новых опыта, по ОДНОМУ изменению относительно контроля:

- backbone_lr: inherited multiplier.3 (9e-5вместо3e-5);
- weight_decay: wd.001вместо.01;
- ema: decay.99вместо.999.

У каждого тот же seed11, те же627661train/58811validation, данные/маски/teacher
prior unchanged. Все начинают с ОДНОГО компактного checkpoint
reg_mae_refine_v1/run/candidate.pt, затем одинаково создают ExpandedReg с нулевыми
новыми residual-блоками. Это повторное обучение стадии expansion с другими
гиперами, не смешение новых вариантов с дообучением готового ExpandedReg.
Architecture, dropout, loss, batch, maximum16epochs,patience,precision и data
sampling фиксированы. Взаимодействия гиперпараметров этим трёхточечным опытом
не исследуются; полноценный глобальный HPO/SOTA не заявляется.

## Контроль реализации

Frozen reg_expanded_engine.py и старые веса/receipts не меняются. Новый
reg_expanded_tuning.py параметризует тот же алгоритм. CPU test с default config
показывает БИТ-В-БИТ одинаковые student/EMA weights против старого engine после
обучения. Это проверка кода на fixture, не новая полная GPU реплика исторического
контроля; исходный seed11контроль переиспользуется по проверенным receipts.

Canonical HP dictionary входит в resume fingerprint. EMA нельзя незаметно
поменять между profile/resume; это отлавливает отдельный тест. Полные trials
сохраняют optimizer/RNG/shuffle state и выбранный по validation EMA checkpoint.
CLI автоматически продолжает epoch-complete partial checkpoint с теми же
источниками/HP; повтор завершённого trial требует совпадения exported weights,
HP,data и source hashes. Completed jobs не повторяются StagePlan journal.

## Выбор и подтверждение

Все три seed11trial должны закончиться до выбора. Сравнивается только full
validation macroMAE, фиксируется winner. Никаких test score в selector; входы с
test/test_mae/test_brier отвергаются. Также проверяются данные, initialization,
HP, число train/validation строк, parameter count и завершение каждого trial.

Winner должен превзойти0.409193596не меньше чем на0.5% (порог0.407147628).
Тогда запускается ТОЛЬКО этот режим с seed23: тот же fixed prior, новая
инициализация добавленных блоков/перемешивание/dropout. Тестовый checkpoint
остаётся заранее выбранным seed11winner; seed23не используется для выбора более
удачного seed. Seed23должен также пройтитотже validation порог, иначеNO_GO безtest.

Это проверка устойчивости по второму seed, не строгая paired causal ablation:
нового seed23baseline нет. Определять вклад отдельных гиперпараметров за пределами
этого scope нельзя. Даже успешный вариант требует независимого подтверждения для
релиза, поскольку public test ранее неоднократно просматривался.

После финального gate только ОДИН seed11checkpoint сравнивается на том же62582
public test с frozen publishedMalinois. Никакого тестирования каждогоtrial или
подбора по test. При провале любого validation/confirmation gate testнечитается.
MAEглавная,Brierвторичнаясvalidationкалибровкой,parityIDs/y/masks обязательна.
Исходная1762671architecture и лучший старый checkpoint остаются доступны.

## Новый явный ресурсный лимит

Предыдущий R2 budget оставил196.1348s — полноценный tuningтуда не помещается.
Этот НОВЫЙ запрос пользователя на ExpandedReg tuning получает отдельный study
cap14400s (до4часов) GPU0. Старый ledger/расходы/остаток не сбрасываются:
budget_ledger.json записывает оба значения и причину нового этапа. GPU1 не трогать.
Никаких дополнительных автоматических architectures/seeds за этим лимитом.

Исторический измеренный runtime того же ExpandedReg/data/batch используется для
admission перед каждым полнымtrial: суммаprofile+continuation×1.15+60s должна
быть<=3500s и помещаться в остаток с резервом180s. Каждыйtrial/confirmation cap3500s;
весь study4h. На прежней GPU фактические триtrials около2.5h, сconfirmation около
3.3h; это оценка, не обещание. По admission/time failure сохраняются checkpoints,
лимит не увеличивается. Если нет подходящегоseed11trial, confirmation пропускается.

## Файлы и выполнение

configs/evaluation/expanded_hpo_v1.json — замороженный план вариантов;
run_expanded_hpo.py — проверка контроля, ledger, input hashes и последовательные
jobs; train_expanded_trial.py — параметризованное обучение;
select_expanded_trial.py/gate_expanded_hpo.py — validation/seed проверка;
evaluate_expanded_hpo.py — единственный условный public-test comparison.

Artifacts: artifacts/expanded_hpo_v1/status.json, execution/status.json,
trials/<name>/training_result.json, selection.json, confirmation/training_result.json,
run/training_result.json, comparison.json. Не дублировать запущенный study или
менять source_snapshot. При подтверждённо мёртвом coordinator восстановление через
scripts/run_decision_stage_v2.py --plan artifacts/expanded_hpo_v1/execution_plan.json
--resume, с сохранением elapsed/job budgets. Старый top-level status может
требовать сверки с authoritative execution/status.json после generic resume.

Данные/веса остаются ignored LOCAL_USE. Новых datasets/teacher predictions нет.
Результаты заранее не известны; гипотеза о недостаточно настроенных гиперах
проверяется, а не объявляется доказанным объяснением отставания.
