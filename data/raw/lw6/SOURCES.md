# Источники данных ЛР №6

Снимки получены 10 декабря 2026 года. Скрипт очистки читает их без записей в этот каталог и выводит SHA-256.

## MBTA Gated Station Entries

Поставщик Massachusetts Bay Transportation Authority, лицензия CC0. [Описание и метаданные](https://www.arcgis.com/home/item.html?id=001c177f07594e7c99f193dde32284c9).

`mbta_entries.json` — байты ответа официального запроса к таблице [GSE/FeatureServer/0](https://services1.arcgis.com/ceiitspzDAHrdGO1/arcgis/rest/services/GSE/FeatureServer/0). Провайдер отфильтровал две соседние станции Green Line, Copley и Arlington, 12 суббот и начала пяти получасовых интервалов с 15:30 до 17:30 по времени Бостона. Одни строки соответствуют успешным валидациям за интервал, в том числе могут включать касания сотрудников. Исходы без взаимодействия с воротами в записи не наблюдаются.

```
where=station_name IN ('Copley','Arlington') AND route_or_line = 'Green Line' AND service_date IN (TIMESTAMP '2025-09-06 04:00:00', TIMESTAMP '2025-09-13 04:00:00', TIMESTAMP '2025-09-20 04:00:00', TIMESTAMP '2025-09-27 04:00:00', TIMESTAMP '2025-10-04 04:00:00', TIMESTAMP '2025-10-11 04:00:00', TIMESTAMP '2025-10-18 04:00:00', TIMESTAMP '2025-10-25 04:00:00', TIMESTAMP '2025-11-01 04:00:00', TIMESTAMP '2025-11-08 05:00:00', TIMESTAMP '2025-11-15 05:00:00', TIMESTAMP '2025-11-22 05:00:00') AND time_period IN ('(15:30:00)', '(16:00:00)', '(16:30:00)', '(17:00:00)', '(17:30:00)')
outFields=service_date,time_period,station_name,route_or_line,stop_id,gated_entries
orderByFields=service_date,station_name,time_period, ObjectId
returnGeometry=false
f=json
```

SHA-256 `da878737e114071bf2a16cefa742bdcad8d39c7dc808571b3dc31af1f1f94528`.

## Wang et al. (2024), S1 File

Yingping Wang, Rui Yuan, Xueying Tong, Zongning Bai, Yutong Hou. *Towards simulation optimization of subway station considering refined passenger behaviors*. PLOS ONE 19(6), e0304081. [Статья](https://doi.org/10.1371/journal.pone.0304081), [приложение S1](https://doi.org/10.1371/journal.pone.0304081.s001). Лицензия Creative Commons Attribution, © 2024 Wang et al.

`wang_2024_s1.docx` — неизменённое приложение S1. Из таблицы 1 читаются обе колонки Fare checking ways. Открыты 40 чисел по карте и 40 по коду, дальше авторы поставили многоточие. В контрольных экспериментах используются только открытые значения. Секунды преобразуются в модельные минуты в `fit_inputs.py`. Исходные данные досмотра и демографии в модель не входят.

SHA-256 `db4f06c339e39d50cc33ebc973b7fa3a3c1f01002a317379f8d991c2f599d34e`.

## Баку

[Посуточные валидации Бакинского метрополитена](https://opendata.az/en/@baki-metropoliteni/stansiyalar-uzre-gundelik-sernisin-gedislerinin-sayi/r/01d12a6f-c4d9-4bb3-a0e2-01b244ca9c00) используются как контекст масштаба. [Проверка ЛР №1](../../../reports/lw1_data_check.txt) хранит даты и числа. Из суточных данных не извлекаются интервалы прибытия или длительности проходов.
