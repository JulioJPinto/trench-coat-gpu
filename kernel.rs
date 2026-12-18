use std::arch::wasm32::*;

// All matrix widths are multiples of 16. JS reserves the buffers above the stack.
#[no_mangle]
pub unsafe extern "C" fn project(w: *const i8, scale: *const f32, x: *const f32, y: *mut f32, rows: usize, cols: usize) {
    for r in 0..rows {
        let mut acc = f32x4_splat(0.);
        for i in (0..cols).step_by(16) {
            let packed = v128_load(w.add(r * cols + i).cast());
            for (j, half) in [i16x8_extend_low_i8x16(packed), i16x8_extend_high_i8x16(packed)].into_iter().enumerate() {
                let input = x.add(i + j * 8);
                let a = f32x4_convert_i32x4(i32x4_extend_low_i16x8(half));
                let b = f32x4_convert_i32x4(i32x4_extend_high_i16x8(half));
                acc = f32x4_add(acc, f32x4_mul(a, v128_load(input.cast())));
                acc = f32x4_add(acc, f32x4_mul(b, v128_load(input.add(4).cast())));
            }
        }
        let sum = f32x4_extract_lane::<0>(acc) + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc) + f32x4_extract_lane::<3>(acc);
        *y.add(r) = sum * *scale.add(r);
    }
}
