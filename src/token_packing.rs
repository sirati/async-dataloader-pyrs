const BITS_PER_TOKEN: usize = 17;

pub fn packed_byte_size(num_tokens: usize) -> usize {
    (num_tokens * BITS_PER_TOKEN + 7) / 8
}

/// Pack token IDs as 17-bit values, MSB-first (numpy.packbits compatible).
pub fn encode_tokens(token_ids: &[u32]) -> Vec<u8> {
    let total_bits = token_ids.len() * BITS_PER_TOKEN;
    let num_bytes = (total_bits + 7) / 8;
    let mut out = vec![0u8; num_bytes];

    for (i, &tok) in token_ids.iter().enumerate() {
        let bit_offset = i * BITS_PER_TOKEN;
        for b in 0..BITS_PER_TOKEN {
            let bit_val = (tok >> (BITS_PER_TOKEN - 1 - b)) & 1;
            if bit_val == 1 {
                let global_bit = bit_offset + b;
                out[global_bit / 8] |= 1 << (7 - (global_bit % 8));
            }
        }
    }

    out
}

/// Unpack 17-bit packed bytes to token IDs.
pub fn decode_tokens(data: &[u8], num_tokens: usize) -> Vec<u32> {
    let mut tokens = vec![0u32; num_tokens];

    for i in 0..num_tokens {
        let bit_offset = i * BITS_PER_TOKEN;
        let mut val: u32 = 0;
        for b in 0..BITS_PER_TOKEN {
            let global_bit = bit_offset + b;
            let byte_idx = global_bit / 8;
            let bit_idx = 7 - (global_bit % 8);
            if byte_idx < data.len() && (data[byte_idx] >> bit_idx) & 1 == 1 {
                val |= 1 << (BITS_PER_TOKEN - 1 - b);
            }
        }
        tokens[i] = val;
    }

    tokens
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let ids = vec![0, 1, 127, 128, 128255, 0, 65535];
        let packed = encode_tokens(&ids);
        assert_eq!(packed.len(), packed_byte_size(ids.len()));
        let decoded = decode_tokens(&packed, ids.len());
        assert_eq!(ids, decoded);
    }

    #[test]
    fn single_token() {
        let ids = vec![42];
        let packed = encode_tokens(&ids);
        let decoded = decode_tokens(&packed, 1);
        assert_eq!(ids, decoded);
    }

    #[test]
    fn empty() {
        let packed = encode_tokens(&[]);
        assert!(packed.is_empty());
        let decoded = decode_tokens(&packed, 0);
        assert!(decoded.is_empty());
    }
}
