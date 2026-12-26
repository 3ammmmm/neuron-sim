"""Load-time refusal of wrap chains the tendon step cannot build."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from neuron_sim.runtime import loader
from neuron_sim.rigid.tendons.tendon.static import chain_indices, check_supported
from neuron_sim.types import WrapType


def chain_model(first, second):
    return mujoco.MjModel.from_xml_string(f'''
      <mujoco>
        <worldbody>
          <site name="p0" pos=".2 .05 0"/>
          <geom name="g1" type="{first}" pos="1 0 0" size=".15 .05"/>
          <site name="s1" pos="1 1 0"/>
          <body name="link" pos="1 0 0">
            <joint name="elbow" axis="0 0 1"/>
            <geom name="g2" type="{second}" pos=".45 0 0" size=".15 .05"/>
            <site name="s2" pos=".45 1 0"/>
            <site name="p1" pos=".9 -.1 0"/>
          </body>
        </worldbody>
        <tendon><spatial>
          <site site="p0"/><geom geom="g1" sidesite="s1"/><geom geom="g2" sidesite="s2"/><site site="p1"/>
        </spatial></tendon>
      </mujoco>''')


def sphere_chain_model(first, second):
    """A two-geom wrap chain with the given shapes, edited into the compiled model.

    The MuJoCo compiler (4.1) refuses such a chain in XML ("a wrapping chain only supports
    cylinders"), so the sphere reaches the loader only through an MjModel edited after
    compilation; the load-time refusal is what guards that path.
    """
    mjm = chain_model("cylinder", "cylinder")
    wraps = np.flatnonzero(mjm.wrap_type == mujoco.mjtWrap.mjWRAP_CYLINDER)
    for wrap, shape in zip(wraps, (first, second), strict=True):
        if shape == "sphere":
            mjm.wrap_type[wrap] = mujoco.mjtWrap.mjWRAP_SPHERE
            mjm.geom_type[mjm.wrap_objid[wrap]] = mujoco.mjtGeom.mjGEOM_SPHERE
    return mjm


def test_cylinder_chain_is_accepted():
    model = loader.put_model(chain_model("cylinder", "cylinder"))
    check_supported(model)
    assert len(chain_indices(model)) == 1


@pytest.mark.parametrize("shapes", [("sphere", "sphere"), ("sphere", "cylinder"), ("cylinder", "sphere")])
def test_chain_with_a_sphere_is_refused_when_the_sim_is_made(shapes):
    import neuron_sim as ns
    from neuron_sim.errors import UnsupportedModelError

    mjm = sphere_chain_model(*shapes)
    with pytest.raises(NotImplementedError, match=r"^tendon: chain with non-cylinder geometry in tendon 0;"):
        loader.put_model(mjm)
    with pytest.raises(UnsupportedModelError, match="tendon: chain with non-cylinder geometry in tendon 0; "
                                                    "every geom") as caught:
        ns.Sim(mjm)
    assert str(caught.value).endswith("must be a cylinder")


@pytest.mark.parametrize("index", [0, 1])
def test_check_refuses_an_edited_engine_model(index):
    # The check itself, on an engine model whose wrap types were edited after loading.
    model = loader.put_model(chain_model("cylinder", "cylinder"))
    kinds = np.array(model.wrap_type)
    geoms = np.flatnonzero(kinds == WrapType.CYLINDER)
    assert geoms.size == 2
    kinds[geoms[index]] = WrapType.SPHERE
    edited = replace(model, arrays={**model.arrays, "wrap_type": kinds})
    with pytest.raises(NotImplementedError, match="non-cylinder"):
        check_supported(edited)
