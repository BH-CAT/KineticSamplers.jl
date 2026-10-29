using Walnuts
using Documenter

DocMeta.setdocmeta!(Walnuts, :DocTestSetup, :(using Walnuts); recursive = true)

makedocs(;
    modules = [Walnuts],
    authors = "Paul Tiede <ptiede91@gmail.com> and contributors",
    sitename = "Walnuts.jl",
    format = Documenter.HTML(;
        canonical = "https://ptiede.github.io/Walnuts.jl",
        edit_link = "main",
        assets = String[],
    ),
    pages = [
        "Home" => "index.md",
        "Pooled adaptation" => "pooled.md",
        "Stiff modes in MCLMC" => "stiff_modes.md",
        "Step halving in MCLMC" => "halving.md",
    ],
)

deploydocs(;
    repo = "github.com/ptiede/Walnuts.jl",
    devbranch = "main",
)
