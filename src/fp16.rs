//! IEEE 754 binary16 to f32: the Espresso weights are stored as fp16.

// ============================================================================
// IEEE 754 binary16 (fp16) -> f32 conversion
// ============================================================================

#[inline]
pub fn to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = ((e + 127) as u32) << 23;
            sign | f_exp | (m << 13)
        }
    } else if exp == 31 {
        // Inf or NaN
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        let f_exp = (exp + 112) << 23;
        sign | f_exp | (mant << 13)
    };
    f32::from_bits(f_bits)
}
