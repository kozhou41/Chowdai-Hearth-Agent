use std::{env, path::PathBuf};

fn path(key: &str, default: PathBuf) -> PathBuf {
    println!("cargo:rerun-if-env-changed={key}");
    let dir = env::var_os(key).map(PathBuf::from).unwrap_or(default);
    assert!(
        dir.is_dir(),
        "Set {key} to a directory, got {}",
        dir.display()
    );
    dir
}

fn main() {
    let envs = PathBuf::from(env::var_os("USERPROFILE").unwrap()).join("miniconda3/envs");
    let torch = path(
        "TORCH_ROOT",
        envs.join("hearthpilot/Lib/site-packages/torch"),
    );
    let cuda = envs.join("hearthpilot_cu128_dev/Library");
    let cuda_inc = path("CUDA_INC", cuda.join("include"));
    let cuda_lib = path("CUDA_LIB", cuda.join("lib"));

    println!("cargo:rerun-if-changed=cpp");
    cc::Build::new()
        .cpp(true)
        .static_crt(false)
        .warnings(false)
        .flags([
            "/std:c++20",
            "/Zc:__cplusplus",
            "/EHsc",
            "/bigobj",
            "/utf-8",
        ])
        .define("NOMINMAX", None)
        .define("_ITERATOR_DEBUG_LEVEL", "0")
        .include(torch.join("include"))
        .include(torch.join("include/torch/csrc/api/include"))
        .include(cuda_inc)
        .files([
            "cpp/engine.cpp",
            "cpp/batch.cpp",
            "cpp/graph.cpp",
            "cpp/model.cpp",
        ])
        .compile("hp_engine");

    for dir in [torch.join("lib"), cuda_lib] {
        println!("cargo:rustc-link-search=native={}", dir.display());
    }
    for lib in [
        "torch",
        "torch_cpu",
        "torch_cuda",
        "c10",
        "c10_cuda",
        "cudart",
    ] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
}
