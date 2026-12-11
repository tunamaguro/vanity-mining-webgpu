//! Checks that the generated shaders in `src/shaders` (field_limbs.wgsl, field_mul.wgsl and
//! field_mul_int64.wgsl) are what tests/fieldgen generates.
//!
//! ```sh
//! VANITY_REGENERATE=1 cargo test --test codegen   # rewrite the files after changing fieldgen
//! ```
//!
//! The field arithmetic is written out without loops or arrays indexed at run time. GPU
//! compilers do not reliably unroll loops, and an array indexed with a loop counter ends up in
//! slow per-thread memory instead of registers, so the code is generated straight-line.

mod fieldgen;

use std::path::Path;

#[test]
fn field_shaders_are_up_to_date() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/shaders");
    let regenerate = std::env::var_os("VANITY_REGENERATE").is_some();
    for (name, generated) in fieldgen::generate() {
        let path = dir.join(name);
        if regenerate {
            std::fs::write(&path, &generated).unwrap_or_else(|e| panic!("write {name}: {e}"));
            continue;
        }
        let committed = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(
            committed == generated,
            "src/shaders/{name} is out of date: run VANITY_REGENERATE=1 cargo test --test codegen"
        );
    }
}
