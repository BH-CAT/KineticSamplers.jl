using KineticSamplers
using Documenter

DocMeta.setdocmeta!(KineticSamplers, :DocTestSetup, :(using KineticSamplers); recursive = true)

makedocs(;
    modules = [KineticSamplers],
    authors = "Paul Tiede <ptiede91@gmail.com> and contributors",
    sitename = "KineticSamplers.jl",
    checkdocs = :public,
    format = Documenter.HTML(;
        canonical = "https://ptiede.github.io/KineticSamplers.jl",
        edit_link = "main",
        assets = String[],
    ),
    pages = [
        "Home" => "index.md",
        "API" => "api.md",
        "Pooled adaptation" => "pooled.md",
        "Stiff modes in MCLMC" => "stiff_modes.md",
        "Step halving in MCLMC" => "halving.md",
    ],
)

deploydocs(;
    repo = "github.com/ptiede/KineticSamplers.jl",
    devbranch = "main",
)
