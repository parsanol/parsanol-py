//! Extension-module link args (macOS `-undefined dynamic_lookup`), which
//! PyO3 leaves to the extension crate's build script, plus hiding the
//! statically linked engine C ABI from the Linux export table
//! (`--exclude-libs,ALL`, which applies to the engine rlib archive) so an
//! `RTLD_GLOBAL` cpython process can never interpose the extension's
//! engine copy over the vendored cdylib's.
fn main() {
    pyo3_build_config::add_extension_module_link_args();
    match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("linux") | Ok("android") => {
            println!("cargo:rustc-cdylib-link-arg=-Wl,--exclude-libs,ALL");
        }
        _ => {}
    }
    println!("cargo:rerun-if-changed=build.rs");
}
