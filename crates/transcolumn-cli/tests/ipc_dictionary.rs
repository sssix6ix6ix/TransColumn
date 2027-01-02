use std::{error::Error, fs::File, process::Command, sync::Arc};

use arrow_array::{
    ArrayRef, BinaryArray, DictionaryArray, Int16Array, LargeStringArray, RecordBatch, StringArray,
    types::Int16Type,
};
use arrow_ipc::writer::FileWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

#[test]
fn commands_transfer_only_supported_dictionary_values() -> Result<(), Box<dyn Error>> {
    let cases: [(ArrayRef, bool); 3] = [
        (Arc::new(StringArray::from(vec!["", "abc"])), true),
        (
            Arc::new(BinaryArray::from(vec![b"".as_slice(), b"\xff"])),
            true,
        ),
        (Arc::new(LargeStringArray::from(vec!["", "abc"])), false),
    ];
    for (values, supported) in cases {
        let keys = Int16Array::from(vec![Some(1), None, Some(0)]);
        let column = DictionaryArray::<Int16Type>::try_new(keys, values)?;
        let batch = RecordBatch::try_from_iter([("item", Arc::new(column) as ArrayRef)])?;
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input.arrow");
        let mut writer = FileWriter::try_new(File::create(&input)?, &batch.schema())?;
        writer.write(&batch)?;
        writer.finish()?;
        for name in ["ipc-to-parquet", "convert"] {
            let output = dir.path().join(format!("{name}.parquet"));
            let mut command = Command::new(env!("CARGO_BIN_EXE_transcolumn"));
            command.arg(name).arg(&input).arg(&output);
            if name == "convert" {
                command.args(["--from", "ipc", "--to", "parquet"]);
            }
            let result = command.output()?;
            let error = String::from_utf8_lossy(&result.stderr);
            assert_eq!(result.status.success(), supported, "{error}");
            if supported {
                let mut reader =
                    ParquetRecordBatchReaderBuilder::try_new(File::open(&output)?)?.build()?;
                assert_eq!(reader.next().unwrap()?, batch);
                assert!(reader.next().is_none());
            } else {
                assert!(
                    error.contains("LargeUtf8") && error.contains("item"),
                    "{error}"
                );
                assert!(!output.exists());
            }
        }
    }
    Ok(())
}
