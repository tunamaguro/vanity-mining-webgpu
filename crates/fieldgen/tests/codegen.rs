//! Checks that vanity-core's `src/shaders/field_limbs.wgsl` is what this crate generates.

#[test]
fn field_limbs_is_up_to_date() {
    let committed = std::fs::read_to_string(fieldgen::output_path()).unwrap_or_default();
    assert!(
        committed == fieldgen::generate(),
        "vanity-core's src/shaders/field_limbs.wgsl is out of date: run `cargo run -p fieldgen`"
    );
}
