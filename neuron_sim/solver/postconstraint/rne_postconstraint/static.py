from neuron_sim.types import Binding

STAGES = ("mj_forward",)

BINDING = Binding(
    segment="rne_postconstraint",
    reads=("cdof", "cdof_dot", "qvel", "qacc", "cinert", "cvel", "xfrc_applied", "xipos",
           "subtree_com", "xpos", "xmat", "xquat", "efc_active", "efc_force", "contact_cand", "contact_geom",
           "contact_pos", "contact_frame", "contact_friction", "contact_adhesion", "actuator_force",
           "ten_length", "ten_velocity", "ten_J", "site_xpos", "ten_wrapadr", "ten_wrapnum", "wrap_obj", "wrap_xpos"),
    writes=("cacc", "cfrc_ext", "cfrc_int"),
)
