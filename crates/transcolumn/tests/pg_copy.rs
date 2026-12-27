use anyhow::{Result, bail};
use std::io::{self, Read};
use transcolumn::pg_copy::{CHUNK_SIZE, CopyEvent, read_binary_copy};

// PostgreSQL 16.2 COPY TO STDOUT. The exact query is in the README.
const SAMPLE: &[u8] = include_bytes!("fixtures/pg_copy.bin");
const SCHEMA: [&str; 3] = ["INTEGER", "TEXT", "BYTEA"];

fn header(flags: u32, extension_len: i32) -> Vec<u8> {
    let mut bytes = b"PGCOPY\n\xff\r\n\0".to_vec();
    bytes.extend(flags.to_be_bytes());
    bytes.extend(extension_len.to_be_bytes());
    bytes
}

fn count(reader: impl Read, width: usize) -> Result<u64> {
    read_binary_copy(reader, &vec![(); width], |_| Ok(()))
}

fn verify_sample(reader: impl Read) -> Result<()> {
    let fields: [Option<&[u8]>; 9] = [
        Some(&42i32.to_be_bytes()),
        Some("Привет".as_bytes()),
        Some(&[0, 255]),
        Some(&(-7i32).to_be_bytes()),
        Some(b""),
        None,
        None,
        None,
        Some(b""),
    ];
    let mut seen = 0;
    let mut rows = 0;
    let total = read_binary_copy(reader, &SCHEMA, |event| {
        match event {
            CopyEvent::Field {
                index,
                column,
                data,
                remaining,
            } => {
                assert_eq!(index, seen % 3);
                assert_eq!(*column, SCHEMA[index]);
                assert_eq!(data, fields[seen]);
                assert_eq!(remaining, 0);
                seen += 1;
            }
            CopyEvent::RowEnd { oid } => {
                assert_eq!(oid, None);
                rows += 1;
                assert_eq!(seen, rows * 3);
            }
        }
        Ok(())
    })?;
    assert_eq!((total, rows, seen), (3, 3, fields.len()));
    Ok(())
}

#[test]
fn postgres_output_at_every_split_preserves_null_empty_and_binary() -> Result<()> {
    for split in 0..=SAMPLE.len() {
        let (a, b) = SAMPLE.split_at(split);
        verify_sample(a.chain(b))?;
    }
    // Exercise simultaneous splits inside every count, length and value.
    verify_sample(ShortReads(SAMPLE, 1))?;
    Ok(())
}

struct ShortReads<R>(R, usize);

impl<R: Read> Read for ShortReads<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        assert!(out.len() <= CHUNK_SIZE);
        let len = out.len().min(self.1);
        self.0.read(&mut out[..len])
    }
}

#[test]
fn streams_large_extensions_and_values_in_bounded_chunks() -> Result<()> {
    let len = 2 * CHUNK_SIZE + 3;
    let mut row = 1i16.to_be_bytes().to_vec();
    row.extend((len as i32).to_be_bytes());
    let bytes = header(0, len as i32);
    let stream = bytes
        .as_slice()
        .chain(io::repeat(0xaa).take(len as u64))
        .chain(row.as_slice())
        .chain(io::repeat(0xbb).take(len as u64))
        .chain(&[255, 255][..]);
    let mut chunks = Vec::new();
    let rows = read_binary_copy(ShortReads(stream, 97), &["BYTEA"], |event| {
        match event {
            CopyEvent::Field {
                data, remaining, ..
            } => {
                let bytes = data.unwrap();
                assert!(bytes.iter().all(|&b| b == 0xbb));
                chunks.push((bytes.len(), remaining));
            }
            CopyEvent::RowEnd { .. } => assert_eq!(chunks.len(), 3),
        }
        Ok(())
    })?;
    assert_eq!(rows, 1);
    assert_eq!(
        chunks,
        [(CHUNK_SIZE, CHUNK_SIZE + 3), (CHUNK_SIZE, 3), (3, 0)]
    );
    Ok(())
}

#[test]
fn requires_complete_header_fields_and_trailer() {
    for end in 0..SAMPLE.len() {
        assert!(count(&SAMPLE[..end], 3).is_err(), "accepted {end} bytes");
    }
    let mut damaged = SAMPLE.to_vec();
    damaged[10] = 1;
    assert!(count(&damaged[..], 3).is_err());
    let mut extra = SAMPLE.to_vec();
    extra.push(0);
    assert!(count(&extra[..], 3).is_err());
    assert!(count(SAMPLE, 2).is_err());
    assert!(count(SAMPLE, 4).is_err());
    assert!(count(SAMPLE, i16::MAX as usize + 1).is_err());
}

#[test]
fn checks_width_again_on_later_rows() {
    let mut data = header(0, 0);
    data.extend(1i16.to_be_bytes());
    data.extend((-1i32).to_be_bytes());
    data.extend(0i16.to_be_bytes());
    data.extend((-1i16).to_be_bytes());
    let err = count(&data[..], 1).unwrap_err();
    assert!(err.to_string().contains("row 2"), "{err:#}");
}

#[test]
fn propagates_input_errors_even_after_the_trailer() {
    struct Broken;
    impl Read for Broken {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("read failed"))
        }
    }
    for end in [0, SAMPLE.len() - 3, SAMPLE.len()] {
        let err = count(SAMPLE[..end].chain(Broken), 3).unwrap_err();
        assert_eq!(err.root_cause().to_string(), "read failed");
    }
}

#[test]
fn accepts_empty_stream_and_zero_column_rows() -> Result<()> {
    let mut empty = header(0, 0);
    empty.extend((-1i16).to_be_bytes());
    assert_eq!(count(&empty[..], 3)?, 0);
    let mut rows = header(0, 0);
    rows.extend([0, 0, 0, 0, 255, 255]);
    assert_eq!(count(&rows[..], 0)?, 2);
    Ok(())
}

#[test]
fn skips_extensions_and_distinguishes_optional_and_critical_flags() -> Result<()> {
    let mut data = header(0xffff, 7);
    data.extend([255, 255, 0, 4, 1, 2, 3]);
    data.extend(&SAMPLE[19..]);
    for split in 0..=data.len() {
        let (a, b) = data.split_at(split);
        verify_sample(a.chain(b))?;
    }
    for flag in [1 << 17, 1 << 31, 0xffff_ffff] {
        let mut unknown = header(flag, 0);
        unknown.extend((-1i16).to_be_bytes());
        let err = count(&unknown[..], 3).unwrap_err();
        assert!(err.to_string().contains("flag"), "{err:#}");
    }
    Ok(())
}

#[test]
fn legacy_oid_is_separate_from_schema_and_must_be_four_bytes() -> Result<()> {
    let mut copy = header(1 << 16, 0);
    copy.extend(1i16.to_be_bytes());
    copy.extend(4i32.to_be_bytes());
    copy.extend(0x81234567u32.to_be_bytes());
    copy.extend((-1i32).to_be_bytes());
    copy.extend((-1i16).to_be_bytes());
    let mut events = 0;
    read_binary_copy(ShortReads(&copy[..], 1), &["TEXT"], |event| {
        match event {
            CopyEvent::Field { index, data, .. } => assert_eq!((index, data), (0, None)),
            CopyEvent::RowEnd { oid } => assert_eq!(oid, Some(0x81234567)),
        }
        events += 1;
        Ok(())
    })?;
    assert_eq!(events, 2);
    for size in [-1i32, 0, 3, 5] {
        copy[21..25].copy_from_slice(&size.to_be_bytes());
        assert!(count(&copy[..], 1).is_err());
    }
    Ok(())
}

#[test]
fn rejects_invalid_signed_lengths_counts_and_truncated_huge_values() {
    for length in [-1i32, i32::MIN, i32::MAX] {
        let mut bytes = header(0, length);
        bytes.extend((-1i16).to_be_bytes());
        assert!(count(&bytes[..], 1).is_err());
    }
    for length in [-2i32, i32::MIN, i32::MAX] {
        let mut bytes = header(0, 0);
        bytes.extend(1i16.to_be_bytes());
        bytes.extend(length.to_be_bytes());
        bytes.extend((-1i16).to_be_bytes());
        assert!(count(&bytes[..], 1).is_err());
    }
    let mut bytes = header(0, 0);
    bytes.extend((-2i16).to_be_bytes());
    bytes.extend((-1i16).to_be_bytes());
    assert!(count(&bytes[..], 1).is_err());
}

#[test]
fn stops_on_consumer_error_and_never_finishes_a_partial_row() {
    let mut emitted = 0;
    let err = read_binary_copy(SAMPLE, &SCHEMA, |_| {
        emitted += 1;
        bail!("consumer failed")
    })
    .unwrap_err();
    assert_eq!(emitted, 1);
    assert!(format!("{err:#}").contains("consumer failed"));

    let mut complete = 0;
    let result = read_binary_copy(&SAMPLE[..SAMPLE.len() - 3], &SCHEMA, |event| {
        if let CopyEvent::RowEnd { .. } = event {
            complete += 1;
        }
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(complete, 2);
}
