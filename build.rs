use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_torch_lib() -> Option<PathBuf> {
    if let Ok(libtorch) = env::var("LIBTORCH") {
        let p = PathBuf::from(libtorch).join("lib");
        if p.is_dir() {
            return Some(p);
        }
    }

    let output = Command::new("python3")
        .args([
            "-c",
            "import pathlib, torch; print(pathlib.Path(torch.__file__).parent / 'lib')",
        ])
        .output()
        .ok()?;
    if output.status.success() {
        let path_str = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let p = PathBuf::from(path_str);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

fn detect_rocm_root() -> Option<PathBuf> {
    if let Ok(rocm) = env::var("ROCM_PATH") {
        let p = PathBuf::from(rocm);
        if p.is_dir() {
            return Some(p);
        }
    }
    for candidate in ["/opt/rocm/core-10.2", "/opt/rocm"] {
        let p = Path::new(candidate);
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
    }
    None
}

fn push_unique_dir(dirs: &mut Vec<PathBuf>, path: PathBuf) {
    if path.is_dir() && !dirs.iter().any(|existing| existing == &path) {
        dirs.push(path);
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=LIBTORCH");
    println!("cargo:rerun-if-env-changed=LIBTORCH_USE_PYTORCH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    // Emit DT_RPATH (not only DT_RUNPATH) so transitive libs can resolve ROCm SDK libs.
    println!("cargo:rustc-link-arg=-Wl,--disable-new-dtags");

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let torch_lib = detect_torch_lib();

    if let Some(ref torch_lib) = torch_lib {
        push_unique_dir(&mut search_dirs, torch_lib.clone());

        // Bundled PyTorch ROCm SDK wheels sit in site-packages beside `torch/`.
        if let Some(site_packages) = torch_lib.parent().and_then(Path::parent) {
            for rel in [
                "_rocm_sdk_libraries/lib",
                "_rocm_sdk_core/lib",
                "_rocm_sdk_core/lib/host-math/lib",
                "_rocm_sdk_core/lib/rocm_sysdeps/lib",
            ] {
                push_unique_dir(&mut search_dirs, site_packages.join(rel));
            }
        }
    }

    if let Some(rocm_root) = detect_rocm_root() {
        let rocm_lib = rocm_root.join("lib");
        push_unique_dir(&mut search_dirs, rocm_lib.clone());
        push_unique_dir(&mut search_dirs, rocm_lib.join("host-math/lib"));
        push_unique_dir(&mut search_dirs, rocm_lib.join("rocm_sysdeps/lib"));
    }

    for dir in &search_dirs {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-arg=-Wl,-rpath={}", dir.display());
    }

    if let Some(ref torch_lib) = torch_lib {
        if torch_lib.join("libtorch_hip.so").exists() {
            // tch-rs issue #1015: keep libtorch_hip / libc10_hip linked so HIP registers at startup.
            // Also pin transitive ROCm deps here because libtorch_hip.so has DT_RUNPATH, which
            // prevents glibc ld.so from consulting the binary's DT_RPATH for libtorch_hip's own
            // DT_NEEDED entries.
            println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
            println!("cargo:rustc-link-arg=-ltorch_hip");
            println!("cargo:rustc-link-arg=-lc10_hip");
            for soname in [
                "libMIOpen.so.1",
                "libhipfft.so.0",
                "librccl.so.1",
                "librocm-openblas.so.0",
                "librocm_sysdeps_numa.so.1",
                "librocm_sysdeps_liblzma.so.5",
            ] {
                if search_dirs.iter().any(|d| d.join(soname).exists()) {
                    println!("cargo:rustc-link-arg=-l:{soname}");
                }
            }
            println!("cargo:rustc-link-arg=-Wl,--as-needed");
        }
    }
}
