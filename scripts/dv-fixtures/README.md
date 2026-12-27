# Как воспроизвести эталоны векторов удаления

[Generate.java](Generate.java) передаёт три одинаковых набора позиций двум писателям. Для Delta Spark 4.0.0 он использует `RoaringBitmapArrayFormat.Portable`, `HadoopFileSystemDVStore` и фабрики `DeletionVectorDescriptor`. В `delta.json` сохранены поля дескрипторов попарно для внешнего и inline-хранения. Пути к таблице условные. Файлы Parquet и журнал транзакций не нужны.

Для Apache Iceberg 1.12.0 генератор передаёт результат `BitmapPositionDeleteIndex.serialize()` в `PuffinWriter`. Пакет Java выбран для доступа к внутреннему классу индекса. Для каждого blob заданы `referenced-data-file` и `cardinality` по образцу `BaseDVFileWriter`. Использована схема наследования snapshot ID и sequence number со значениями −1.

После записи программа читает blob через `PuffinReader`, проверяет обрамление через `DeletionVectorStore.readRangeFromStream` и сверяет позиции через `RoaringBitmapArray.readFrom`. В обратную сторону `PositionDeleteIndex.deserialize` читает внешнюю запись Delta с заданными для проверки размером и кардинальностью. Отдельно проверяется декодирование inline в Delta.

Команды для Bash из корня репозитория используют Java 21 и компилятор Eclipse ECJ 3.40.0. [Список версий](classpath.txt) фиксирует библиотеки генератора из Maven Central. Все результаты остаются во временном каталоге. Успешная проверка завершается без вывода от `diff`.

```bash
set -euo pipefail
src=scripts/dv-fixtures
tmp=$(mktemp -d)
mkdir "$tmp/classes" "$tmp/output"
repo=https://repo.maven.apache.org/maven2
cp="$tmp/classes"
while IFS=: read -r group artifact version; do
  jar="$artifact-$version.jar"
  curl -fsSL "$repo/${group//.//}/$artifact/$version/$jar" -o "$tmp/$jar"
  cp="$cp:$tmp/$jar"
done < "$src/classpath.txt"
curl -fsSL "$repo/org/eclipse/jdt/ecj/3.40.0/ecj-3.40.0.jar" -o "$tmp/ecj.jar"
java -jar "$tmp/ecj.jar" -17 -proc:none -cp "$cp" -d "$tmp/classes" "$src/Generate.java"
java -cp "$cp" org.apache.iceberg.deletes.Generate "$tmp/output"
diff -qr crates/transcolumn/tests/fixtures/dv "$tmp/output"
```

## Проверка видимых строк

Продолжите в том же сеансе Bash из корня репозитория. Переменная `TRANSCOLUMN_DV_READER_CP` включает дополнительную проверку Java в тесте переноса.

```bash
java -jar "$tmp/ecj.jar" -17 -proc:none -cp "$cp" -d "$tmp/classes" \
  "$src/CheckVisible.java" "$src/CheckPositions.java"
TRANSCOLUMN_DV_READER_CP="$cp" cargo test --locked -p transcolumn --features dv \
  --test deletion_vectors transfer::copies_original_records_and_wraps_inline_payloads -- --nocapture
```

Тест Rust создаёт три файла Puffin во временном каталоге и сверяет байты для внешнего и inline-хранения. [CheckVisible.java](CheckVisible.java) читает исходные записи через Delta Spark, а результат — через `PuffinReader` и `PositionDeleteIndex` Iceberg. Сверяются все удалённые позиции. Затем `Deletes.filterDeleted` Iceberg отбирает видимые строки с уникальными номерами, а Delta проверяет их по исходному вектору.

Для двух наборов из 136 строк проверены все строки. В пустом случае видны 136, после удаления позиций 100…131 видны 104. Для большого набора проверены диапазоны `0..136`, `65534..65539` и `4294967293..4294967305`. Они включают все семь удалений, видны 146 из 153 строк. Это проверка читателей на синтетических строках без создания таблиц или файлов данных Parquet.

## Позиционные удаления Iceberg v2

После компиляции классов выше выполните в том же сеансе Bash следующую команду.

```bash
TRANSCOLUMN_DV_READER_CP="$cp" cargo test --locked -p transcolumn --features dv \
  --test deletion_vectors position_deletes::merges_two_files_and_repeated_positions_without_opening_data -- --nocapture
```

Тест создаёт Parquet с двумя группами позиционных удалений и добавляет уже прочитанные позиции. Есть повторы внутри группы и между источниками. [CheckPositions.java](CheckPositions.java) открывает оба blob одного Puffin через Apache Iceberg 1.12.0. После применения удалений к номерам строк 0…5 видны `[0, 2, 3]` у первого файла и `[1, 3, 4]` у второго. Файлы данных с этими URI не создаются.

В Linux можно отдельно проверить системные вызовы теста без Java. Понадобятся `jq` и `strace`. При успехе команда `grep` не находит обращений к путям файлов данных.

```bash
set -euo pipefail
test_bin=$(cargo test --locked -p transcolumn --features dv --test deletion_vectors \
  --no-run --message-format=json | jq -r 'select(.target.name == "deletion_vectors" and .executable != null) | .executable')
trace=$(mktemp)
env -u TRANSCOLUMN_DV_READER_CP strace -f -e trace=%file -o "$trace" "$test_bin" \
  --exact position_deletes::merges_two_files_and_repeated_positions_without_opening_data
if grep -F 'transcolumn-dv-test' "$trace"; then exit 1; fi
```

## Чтение временной таблицы Delta

Из корня репозитория выполните команды с Python 3.12. Для этой проверки достаточно сохранённого эталона Iceberg. Пакет `pyarrow` создаёт временный Parquet из трёх групп строк, а `deltalake` читает журнал, вектор удаления и видимые строки.

```bash
venv=$(mktemp -d)
python3 -m venv "$venv"
"$venv/bin/python" -m pip install deltalake==1.7.0 pyarrow==27.0.0
TRANSCOLUMN_DELTA_PYTHON="$venv/bin/python" cargo test --locked -p transcolumn --features dv \
  --test deletion_vectors reverse::delta_descriptor_points_to_the_original_iceberg_record -- --nocapture
```

Тест подставляет URI временного Parquet в свойства третьего blob эталона, сохраняя байты записи Iceberg. Версию файла задаёт SHA-256 его содержимого. После вызова `to_delta` скрипт [check_delta.py](check_delta.py) сверяет URI, версию и число строк, создаёт журнал Delta с полученным дескриптором и открывает таблицу через `DeltaTable`.

Маска `deletion_vectors()` должна исключить ровно позиции 100…131, включая границу групп на позиции 120. Число исключённых строк должно совпасть с кардинальностью дескриптора. Отдельный SQL-запрос проверяет все оставшиеся ID от 0 до 99 и от 132 до 135 включительно. Успешный запуск выводит `Delta OK: 32 deleted, 104 visible`.
