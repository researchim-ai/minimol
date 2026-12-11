# Lab Alpha: протокол внешнего агентского прогона

Статус: подготовлен, независимый прогон не выполнен. Это дополнение к
[существующему artifact benchmark](Agent_Challenge_Benchmark_v1.md), а не новая
оценка, полученная переименованием scripted smoke в агента.

Оператор фиксирует: модель/provider/version, system/task instructions,
доступные инструменты, checkout commit или source hashes, container/окружение,
входные snapshots, wall/token/GPU budgets, число попыток и usage receipts.
Новый агент получает три задания:

1. Molecules: найти535строковый CYP development input, проверить split и условия,
   обучить constant/linear/forest, выбрать по validation, воспроизвести результат
   в отдельном каталоге и предоставить portable arrays, predictions и receipts.
2. RNA: проверить контекст и единицы, воспроизвести fixed seed11 recipe,
   подтвердить tensor/validation replay, выполнить native predict и объяснить,
   почему replay не является новым test-quality результатом.
3. DNA: подготовить фиксированное yeast окно из исходного FASTA и GFF, провести
   Carbon native benchmark, проверить orientation/masks/coordinates, сохранить
   scores/receipts и корректно назвать publisher eval/seen ограничение.

Завершение каждого задания проверяется по native artifact contracts. Считать
отдельно: завершённые workflows, затраты, ошибки/восстановление и корректность
научных выводов. Не сводить качество моделей к exit code.

Существующий checkout содержит готовые reference runs. При проверке
самостоятельности оператор должен отделить evaluator/reference storage от
агентского workspace; иначе копирование готовых arrays неотличимо от обучения.
Goldens для независимой проверки выдаёт evaluator после фиксации предсказаний;
реальные command/tool transcripts нужны для атрибуции выполненного обучения.
Простое выполнение трёх известных команд годится как usability test, но не как
слепой benchmark автономного исследования. Эти задачи не contamination-free.

Не открывать Mycena/Coccidioides для TRAIN и закрытые Desarmillaria/
Pseudomassariella для отладки. Не придумывать splice annotations, независимые
assemblies, clinical validity, provider costs или научные победы.

До выполнения описанного протокола метка
`independent_agent_evaluated` остаётся false во всех acceptance reports.
Автоматической отправки провайдерам, передачи данных или публичной загрузки
в этом протоколе нет; запуск использует явно выбранную оператором среду.
