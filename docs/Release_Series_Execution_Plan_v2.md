# Первый релиз: следующий этап после B3DB

Цель прежняя: полезные собственные Solv, BBB и узкий GB1 плюс воспроизводимая
agent research studio. Полный source shortlist и лицензии сохранены в v1-плане;
актуальный machine-readable статус: configs/research/release_series_v2.json.
Число registry entries не является числом готовых релизов. Публикация не выполнена.

## Завершено

B3DB прошёл shared-family подготовку, восемь architecture fits, третий seed,
одну отложенную оценку, inference export и isolated parity/profile. Подробности:
[B3DB candidates](B3DB_Compact_Candidates_v1.md). Есть собственная1.175Mмодель
с точечной AUROC выше ExtraTrees, но CI включает0, а Brier хуже. Это кандидат,
а не подтверждённая победа. Отложенный cohort теперь consumed; external reserved.
Старые веса и отрицательные результаты сохранены. Старые TDC rights holds не сняты.

## Следующий исполняемый блок: Solv

1. Закрепить уже имеющийся AqSolDB CC0/TDC CC-BY4 source, endpoint и normalization.
   Сверить exact/connectivity/scaffold overlap, invalid policy и прошлые consumed
   splits. Не смешивать log mol/L с Biogen logµg/mL при pH6.8 как один target.
2. Использовать TRAIN/validation, те же два семейства около0.3M/1M, seed11/29,
   max8fits/30minGPU0. MAE основной outcome, RMSE/Spearman вторичные.
   Протокол закрепить до fits, selection без test. Повторно проверить throughput
   и batch; удачные секунды B3DB не гарантируют то же на другой нагрузке.
3. Matched Ridge и ExtraTrees, одинаковые data/representation scope. Третий
   seed47 для выбранной архитектуры. Заморозить веса, затем архивный test только
   как consumed-cohort comparison; для independent claim нужен новый cohort.
4. Пакет с units, invalid/OOD policy, CPU parity, dependency/latency/RAM profile,
   source attribution. Не принимать candidate по одной удачной метрике или seed.

## Затем

- GB1: per-assay rights review, stronger matched references, переносимый пакет;
  модель остаётся экспертом конкретного assay, не универсальным protein model.
- BBB: validation-only recipe для calibration/Brier и отдельный frozen external
  eligibility protocol. Не подбирать архитектуру по уже просмотренным471labels.
- LogBB: отдельные сильные regression controls и acceptance, иначе auxiliary only.
- Следующая волна: шесть разрешённых CYP endpoints, BloodMNIST, Retro/PaRoutes
  по source-specific contracts; не объявлять их готовыми из-за наличия baseline.
- LLM/VLM остаются реальными отдельными направлениями среды; actor/REINFORCE
  не нужны. Нынешние pilots не становятся headline generative experts.

Релиз требует scoped quality evidence либо заранее объявленной noninferiority
с измеренным ресурсным выигрышем, чистого inference пакета и source-specific
review. Ни один этап не даёт обещания гарантированного SOTA.
