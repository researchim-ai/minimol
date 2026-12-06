# После выбора Apache-2.0 для собственных весов

Актуальные program/queue: `configs/research/release_series_v6.json` и
`configs/research/bio_next_stage_v24.json`.

Выбор лицензии закрыт:владелец проекта явно выбрал Apache-2.0 для собственных
обученных параметров. Default сохраняется для следующих собственных кандидатов
с их source-specific review. Конкретный текущий набор из пяти inference
конфигураций закреплён в `configs/rights/model_weights_v1.json`.
См. [license decision](Model_Weight_License_Decision_v1.md),корневые
`LICENSE-WEIGHTS` и `WEIGHTS_NOTICE.md`,актуальные source notices
`docs/Model_Release_Notices_v1.md`.

Собран новый local licensed preview:LICENSE/NOTICE/source attribution у каждого
пакета,policy/tensor hashes и license metadata. Старые previews/cards сохранены
как история;их старые утверждения о невыбранной license заменены этим решением.
Веса,предсказания,архивные метрики и условия исходных данных не менялись.
Публичной загрузки нет. Это не blanket clearance15неуточнённых TDC источников
или лицензирование чужих base weights/data/code.

Следующий приоритет остаётся исследовательским:

1. Endpoint-compatible Solv adapter:условия/units/phase/measured flags,
   source and structure overlap audit на закреплённых Zenodo источниках.
2. Freeze BBB external eligibility/class-count QC до outcomes;65структурных
   кандидатов не считать independent study.Калибровка пока development-only.
3. Новые сопоставимые cohorts для независимых claims:Solv1997,GB115712 и BBB471
   уже consumed. ВыигрышиSolv/GB1ограничены соответствующими архивами.
4. Следующие CYP/image/retro/LLM/VLM эксперты —по отдельным source/quality
   contracts;не закрывать их количеством registry entries.

Лицензия выбрана;вопрос о её предпочтении повторно не задавать. Публикация
остаётся отдельным действием,которое в этом этапе не выполнялось.
