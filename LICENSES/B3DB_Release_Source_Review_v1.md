# B3DB: авторский источник для новой BBB-модели

Проверено4декабря2026. Авторский репозиторий:
https://github.com/theochem/B3DB ,commit
`75dab1cc607bb7a03f3de5c576cffd223e767844`.
README явно распространяет CC0 на материалы и данные;LICENSE содержит CC0-1.0.
Это data-scope declaration,а не вывод из лицензии чужого training-кода.

Авторы:Fanwang Meng,Yang Xi,Jinfeng Huang,Paul W.Ayers.
Публикация:A curated diverse molecular database of blood-brain barrier
permeability with chemical descriptors,Scientific Data8,289(2021),
doi:10.1038/s41597-021-01069-5. Сохранить научную атрибуцию и дополнительные
цитирования,указанные авторами в закреплённом README.

Закреплены только пять файлов:LICENSE,README,classification TSV,regression TSV
иclassification_external TSV. Всего3090724байта. Перед чтением проверены точный
размер и Git blob SHA1 из дерева указанного commit;локальные SHA256 сохранены.
Ни notebooks,ни Mordred extended archives,ни author weights/code не скачивались
и не исполнялись. Конфигурация:`configs/data/b3db_v1.json`.
Данные находятся в игнорируемом `data/raw/b3db_release_v1`.

Репозиторий различает основнуюclassification-таблицу7807строк иexternal175строк.
Regression содержит1058строк. Их нельзя без QC считать независимыми наборами
или складывать как число уникальных экспериментальных молекул.

Лицензия источника допускает использование и модификации по CC0 в пределах прав
лицензиара. Научная готовность для обучения/релиза отдельна:нужны согласование
endpoint/assay,invalid-SMILES policy,анти-overlap разбиение и model card.
Автоматическая публикация данных или новых моделей этим review не выполняется.
Dataset поддерживает исследование BBB permeability,а не клиническую безопасность
или универсальный прогноз поведения препарата у человека.
