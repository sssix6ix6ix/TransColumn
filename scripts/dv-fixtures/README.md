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
