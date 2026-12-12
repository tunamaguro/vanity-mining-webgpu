//! Writes vanity-core's `src/shaders/field_limbs.wgsl`, after a change to the generator:
//!
//! ```sh
//! cargo run -p fieldgen
//! ```
//!
//! tests/codegen.rs fails until the file is written again.

fn main() {
    std::fs::write(fieldgen::output_path(), fieldgen::generate()).expect("write field_limbs.wgsl");
}
