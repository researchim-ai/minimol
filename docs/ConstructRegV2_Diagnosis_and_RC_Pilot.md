# Что мешает1.88M обогнать Malinois: диагностика и один парный пилот

27Nov2026. Запрос пользователя: разобраться, что нужно сделать. Все прошлые
inputs/weights/receipts сохранены. Диагностика artifacts/reg_construct_diagnosis_v1
выполнена за18.0434s, testнеоткрывался.

## Установлено на58811validation

Исходная1.88M0.38763014 противMalinois0.38182421. Moderate даёт +0.00868519
в общийgap; weak−0.00236171, strong−0.00051756 компенсируют его. Короткий
uniformfinetune добавил moderate+0.00300322 ошибки, одновременно улучшив
strong−0.00231432 иweak−0.00087368. Глобальный выигрыш−0.00018478 неустойчив:
pairedlocusbootstrap95%CI[-0.00086804,+0.00047606]. Не считать победой метода.

Bias наmoderate близок кнулю (исходник:−0.0131/−0.0006/−0.0534), RMSE иразброс
предсказаний вышеMalinois во всех3клетках. Внутриmoderate Spearman ours
0.651/0.639/0.638 противMalinois0.667/0.670/0.658. Проблема включает
различение последовательностей, а не только scale/bias. Диагностическая affine
подгонка поvalidationlabels с5locusfolds даёт0.38641791: всё ещё хужеMalinois.
Эти coefficients НЕcandidate, НЕexport иНЕчестная train-only calibration;
использованы лишь чтобы проверить предел простого исправлениясдвига/масштаба.

Фиксированный SHA-order8192trainprobe: MAE0.21171481, moderate0.21129118,
противvalidationmoderate0.37154973. Это train/heldchromgeneralizationgap,
не доказательство что ёмкости везде достаточно и не полная trainingmetric.

## Измеренная следующая гипотеза

Для full600bp конструкта RCпредставления биологическиэквивалентны; НЕприравниваем
RCтолькоinsert с фиксированнымиадаптерами. Среднее |forward−RC| наvalidation
0.2560, наmoderate0.27638, наtrainprobe0.15318. У каждойориентацииmoderateMAE
~0.399, ихсреднего0.37155: posthocусреднение уже полезно. Но связьdisagreement
состаточнойошибкойmoderate слабаяSpearman0.146; это НЕдоказательство причинности
иНЕгарантия что регуляризация улучшитметрику послеусреднения.

Источники только для принципа/возможности метода:
- Zhou et al.2022: https://proceedings.mlr.press/v165/zhou22a.html — posthocconjoined
  сильныйbaseline, conjoinedtrain/RCPS не гарантируютприбавку; нашметоднеобъявлятьлучшим.
- Ma2025 preprint: https://arxiv.org/abs/2509.18529 — consistencyregularization
  наDNAмоделях; перенос наGosai CNN требуетсобственнойпроверки.

## Исполняемая проверка, без изменения размера

scripts/run_construct_rc_pair.py; src/minimol/training/construct_rc_finish.py
иconstruct_rc_objective.py. Новыйstage artifacts/reg_construct_rc_pair_v1:
paired_control weight0; rc_consistency weight0.1. Оба сОДНОГО исходногоcheckpoint
0.38763014, seed11, одинаковыйuniformfulltrain627661 идвеэпохи, lr3e-5cosine,
AdamWwd.01,clip1,BF16. Биологическихпримеров256/шаг, concatenatedforward+RC512
(профилированнаябыстраяформа); lossсреднийMAEдвухviews плюс0.1smoothL1beta.25
междуними. Нетновыхпараметров, модель1884227. СовместныйBNbatchобоихviews,
EMA .999**(2*actual_examples/128), одинаковаяполитикавобеихветках.
ValidationFP32/128, eval2viewsmean. Bestвключаетисходник; исходникнеперезаписывать.

Одновременное изменение sampling/архитектуры/источников запрещено этимпилотом.
Обе ветки получают одинаковое число optimizerupdates иviews; разница ровно
consistencyterm. Это локальная причиннаяпроверка при выбранномcheckpoint,
не независимые полныеencoderseeds. Полные3seed/test автоматическинеидут.

Жёсткий cumulativecap1800s наGPU0, старый24hbudgetнеобнулять. Диагностика
18.0434s списана; быстрыйfinetunecost771.0118s уже списан, отдельный4334sreserve
нетронут. Admission поизмеренной4718ex/s с30%запасом и200s eval; дваполныхarms
должныпоместиться. Приwallcut — INCOMPLETE_NOT_COMPARABLE, неговоритьпроэффект.
PROMISING_PILOT только если candidateMAE<=control*.9975, pairedlocusCIupper<0,
клетки/страты нехужеcontrolна0.5%. ПрежнийtargetMalinois0.37800597/guards
показыватьотдельно: локальныйвыигрышнеравенпобедеMalinois.

Еслипилототрицательный, не перебиратьlambda автоматически. Следующийплан
требуетновогообоснования: ошибкаранжирования/нехваткарегуляризации, явное
RCweightsharing илиперераспределениеёмкости изпозиционногоflattenreadout
вконтекстныеблоки прижёсткомcap<=2053591параметров (половинаMalinois).
Transformer/новыедатасеты/дистилляция не вводятся безраздельнойпроверки.
