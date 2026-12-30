use super::*;

fn verify_all(ids: &[u64]) {
    checked_encode::<Vec<u64>>(ids);
    checked_encode::<Delta<Simple8b>>(ids);
    checked_encode::<Delta<StreamVByte>>(ids);
    checked_encode::<EliasFano>(ids);
}

#[test]
fn deletion_vector_examples() {
    verify_all(&[]);
    verify_all(&SPARSE);
    verify_all(&(100..132).collect::<Vec<_>>());
}

#[test]
fn restarts_and_partial_blocks() {
    for n in [1, 3, 119, 120, 121, 239, 240, 241, 479, 480, 481] {
        verify_all(&vec![0; n]);
        verify_all(&vec![u32::MAX as u64; n]);
        // Exercise 1 to 4 byte gaps, including a max gap on a restart.
        let gaps = [
            u32::MAX as u64,
            0,
            255,
            256,
            65_535,
            65_536,
            16_777_215,
            16_777_216,
        ];
        let mut id = 0;
        verify_all(
            &(0..n)
                .map(|i| {
                    id += gaps[i % gaps.len()];
                    id
                })
                .collect::<Vec<_>>(),
        );
    }
}

#[test]
fn unsupported_gaps_are_rejected() {
    let max32 = u32::MAX as u64;
    let max60 = (1 << 60) - 1;
    verify_all(&[0, max32, max32 * 2]);
    for gap in [max32 + 1, max60] {
        checked_encode::<Delta<Simple8b>>(&[0, gap, gap]);
        assert!(Delta::<StreamVByte>::encode(&[0, gap]).is_none());
    }
    for gap in [max60 + 1, u64::MAX] {
        assert!(Delta::<StreamVByte>::encode(&[gap]).is_none());
        assert!(Delta::<Simple8b>::encode(&[0, gap]).is_none());
    }
    let mut ids = vec![0; STRIDE];
    ids.push(u64::MAX);
    assert!(Delta::<StreamVByte>::encode(&ids).is_none());
    assert!(Delta::<Simple8b>::encode(&ids).is_none());
}

#[test]
fn full_unsigned_range() {
    checked_encode::<EliasFano>(&[u64::MAX]);
    checked_encode::<EliasFano>(&[0, 0, 1, 1 << 63, u64::MAX, u64::MAX]);
    let mut ids = vec![0; 2 * STRIDE + 1];
    ids[STRIDE + 1..].fill(u64::MAX);
    checked_encode::<EliasFano>(&ids);
    // A max absolute ID can still have representable gaps.
    let mut ids: Vec<_> = (0..=16).map(|i| i * ((1u64 << 60) - 1)).collect();
    ids.push(u64::MAX);
    checked_encode::<Delta<Simple8b>>(&ids);
}

#[test]
fn decreasing_is_rejected_even_on_restart() {
    let mut ids = vec![5; STRIDE];
    ids.push(4);
    assert!(Delta::<Simple8b>::encode(&ids).is_none());
    assert!(Delta::<StreamVByte>::encode(&ids).is_none());
    assert!(EliasFano::encode(&ids).is_none());
}

#[test]
fn index_and_last_word_are_counted() {
    let ids = [0; STRIDE + 1];
    assert_eq!(checked_encode::<Delta<Simple8b>>(&ids).bytes(), (16, 32));
    assert_eq!(
        checked_encode::<Delta<StreamVByte>>(&ids).bytes(),
        (302, 32)
    );
    assert_eq!(checked_encode::<EliasFano>(&ids).bytes(), (36, 16));
}
