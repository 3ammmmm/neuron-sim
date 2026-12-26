"""Batched major-axis quadrature over local RGB atlas mip chains."""

from neuron_sim.ops.operator import Operator

OPERATOR = Operator(
    name="texture_anisotropic",
    summary="Anisotropic midpoint filtering of runtime RGB atlas rectangles on trn2.",
    reference=("sample_texture_anisotropic", "sample_material_anisotropic"),
    kernel=("build", "BINDING", "MATERIAL_BINDING", "TextureSpec", "bind", "bind_material", "emit",
            "sample_material_anisotropic", "sample_texture_anisotropic"),
    static=(),
    host=(),
    device_entry="sample_texture_anisotropic",
    status="simulator",
    internal=False,
    reference_entry="sample_texture_anisotropic",
    entries=(("sample_material_anisotropic", "sample_material_anisotropic",
              "Anisotropic filtering of material channels bound to atlas rectangles."),),
)
