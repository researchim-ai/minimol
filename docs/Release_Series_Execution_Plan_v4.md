# Серия после упаковки GB1 и усиленной проверки

Актуальные program/queue: `configs/research/release_series_v4.json` и
`configs/research/bio_next_stage_v22.json`. Автопубликации нет.

Solv single/ensemble,BBB single,GB1 single/ensemble имеют переносимые
inference packages,isolated prediction checks,CPU profiles и model/source cards.
Локальный [release preview](Release_Preview_v1.md) собирает только allowlisted
inference payload;он не делает качество или права автоматически подтверждёнными.

Solv сохраняет выигрыш MAE на consumed AqSolDB archive. BBB primary gain не
подтверждён. [Усиленная GB1 проверка](GB1_Compact_Candidates_v1.md) обнаружила
HGB rank control rho0.59603 против single0.46905/ensemble0.51728;
голосование по одной удобной MAE не допускается. GB1 больше не pending package,
но rank acceptance не пройден. Старые веса/положительные и отрицательные отчёты
сохранены,контроли не переименованы в собственный neural winner.

## Следующий исполняемый блок

1. GB1 development: до8заранее заданных fits по TRAIN/VAL,одна основная ranking
   метрика,те же blocked-context groups,match HGB и sparse baselines. Проверить
   target link/robust loss и interaction-aware либо global-epistasis architecture.
   Не выбирать seed по test и не обещать guaranteed win. Размер около19k–100k
   только при измеренной пользе,фиксированный compute budget.
2. Зафиксировать candidate и третийseed до новой оценки. Старые15 712variants
   могут дать только consumed-cohort exploratory replay;для independent claim
   нужен новый заранее объявленный cohort/source contract. Научный acceptance
   и portable package не взаимозаменяемы.
3. Solv: scoped model-weight release decision,source notices и новый совместимый
   measured logS источник для независимой проверки. Не смешиватьpH6.8 logµg/mL
   с AqSolDB log10(mol/L). Existing1 997test не становится независимым повторно.
4. BBB: validation-only calibration/Brier и отдельный external175eligibility,
   study independence не обещать. Chemistryholdout471consumed.
5. После этого следующая серия:reviewed CYP endpoints,BloodMNIST,Retro/PaRoutes,
   каждый со своим assay/split/rights/quality contract. LLM/VLM остаются реальными
   отдельными направлениями,не рекламным переименованием текущих pilots.

Сохраняются15TDCholds,source-specific attribution,raw/weights ignoredGit,
никакого actor/REINFORCE. Публичный релиз и лицензия наших весов не выполнялись.
