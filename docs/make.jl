using KineticSamplers
using Documenter

DocMeta.setdocmeta!(KineticSamplers, :DocTestSetup, :(using KineticSamplers); recursive = true)

makedocs(;
    modules = [KineticSamplers],
    authors = "Paul Tiede <ptiede91@gmail.com> and contributors",
    sitename = "KineticSamplers.jl",
    checkdocs = :public,
    format = Documenter.HTML(;
        canonical = "https://bh-cat.github.io/KineticSamplers.jl",
        edit_link = "main",
        assets = String[],
    ),
    pages = [
        "Home" => "index.md",
        "Guide" => [
            "The warmup" => "adaptation.md",
            "Writing a warmup" => "warmups.md",
            "Retuning after a run" => "retuning.md",
        ],
        "Reference" => ["API" => "api.md", "Warmup API" => "warmup_api.md"],
        "Developer docs" => [
            "How the warmup works" => "warmup_internals.md",
            "Compiling a sampling loop" => "compiled_loops.md",
            "Adding an algorithm" => "extending.md",
            "Stiff modes in MCLMC" => "stiff_modes.md",
            "Step halving in MCLMC" => "halving.md",
        ],
    ],
)

deploydocs(;
    repo = "github.com/BH-CAT/KineticSamplers.jl",
    devbranch = "main",
)
