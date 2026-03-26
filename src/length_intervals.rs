const PLUS_BIN_HI: u32 = 99999;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interval {
    pub lo: u32,
    pub hi: u32,
}

impl Interval {
    pub fn dir_name(&self) -> String {
        format!("{:04}-{:04}", self.lo, self.hi)
    }
}

pub fn compute_intervals(max_seq_len: u32) -> Vec<Interval> {
    let mut intervals = vec![
        Interval { lo: 0, hi: 96 },
        Interval { lo: 97, hi: 128 },
    ];
    let mut lo = 129u32;
    while lo <= max_seq_len {
        let hi = (lo + 127).min(max_seq_len);
        intervals.push(Interval { lo: lo - 1, hi });
        lo = hi + 1;
    }
    intervals.push(Interval {
        lo: max_seq_len,
        hi: PLUS_BIN_HI,
    });
    intervals
}

pub fn interval_for_length(length: u32, max_seq_len: u32) -> Option<Interval> {
    if length == 0 {
        return None;
    }
    if length > max_seq_len {
        return Some(Interval {
            lo: max_seq_len,
            hi: PLUS_BIN_HI,
        });
    }
    if length <= 96 {
        return Some(Interval { lo: 0, hi: 96 });
    }
    if length <= 128 {
        return Some(Interval { lo: 97, hi: 128 });
    }
    let hi = ((length - 1) / 128 + 1) * 128;
    let hi = hi.min(max_seq_len);
    let lo = hi - 128;
    Some(Interval { lo, hi })
}

pub fn quantize_to_128(length: u32) -> u32 {
    (length + 127) / 128 * 128
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interval_boundaries() {
        assert_eq!(interval_for_length(0, 8192), None);
        assert_eq!(
            interval_for_length(1, 8192),
            Some(Interval { lo: 0, hi: 96 })
        );
        assert_eq!(
            interval_for_length(96, 8192),
            Some(Interval { lo: 0, hi: 96 })
        );
        assert_eq!(
            interval_for_length(97, 8192),
            Some(Interval { lo: 97, hi: 128 })
        );
        assert_eq!(
            interval_for_length(129, 8192),
            Some(Interval { lo: 128, hi: 256 })
        );
        assert_eq!(
            interval_for_length(9000, 8192),
            Some(Interval {
                lo: 8192,
                hi: PLUS_BIN_HI
            })
        );
    }

    #[test]
    fn dir_names() {
        assert_eq!(Interval { lo: 0, hi: 96 }.dir_name(), "0000-0096");
        assert_eq!(Interval { lo: 97, hi: 128 }.dir_name(), "0097-0128");
    }

    #[test]
    fn quantize() {
        assert_eq!(quantize_to_128(1), 128);
        assert_eq!(quantize_to_128(128), 128);
        assert_eq!(quantize_to_128(129), 256);
    }
}
