"""Cached tendon-armature indices and straight spatial tendon segments."""

import numpy as np

from neuron_sim.types import Binding, EnableBit, TendonType, TrnType, WrapType

STAGES = ("mj_fwdPosition", "mj_comVel")
BINDING = Binding(
    "tendon_bias",
    ("qfrc_bias", "qvel", "ten_J", "cvel", "cdof", "cdof_dot", "site_xpos", "subtree_com"),
    ("qfrc_bias",),
)


def tables(m):
    """Return active tendon ids and (tendon, site0, site1, divisor) arrays."""
    def build():
        if np.any((m.actuator_trntype == TrnType.TENDON) & (m.actuator_armature != 0)):
            raise NotImplementedError("tendon_bias: actuator armature on tendon transmission")
        active = np.flatnonzero(m.tendon_armature != 0).astype(np.int32)
        if active.size and m.opt.enableflags & EnableBit.SLEEP:
            raise NotImplementedError("tendon_bias: enableflags SLEEP")
        tendons, sites0, sites1, divisors = [], [], [], []
        for tendon in active:
            if m.tendon_type[tendon] == TendonType.FIXED:
                continue
            if m.tendon_type[tendon] != TendonType.SPATIAL:
                raise NotImplementedError(f"tendon_bias: tendon_type {m.tendon_type[tendon]}")
            adr, num = m.tendon_adr[tendon], m.tendon_num[tendon]
            divisor = 1
            for wrap in range(adr, adr + num - 1):
                type0, type1 = m.wrap_type[wrap:wrap + 2]
                if WrapType.PULLEY in (type0, type1):
                    if type0 == WrapType.PULLEY:
                        divisor = m.wrap_prm[wrap]
                    continue
                if type0 != WrapType.SITE or type1 != WrapType.SITE:
                    raise NotImplementedError(
                        f"tendon_bias: geom wrapping or unsupported wrap_type {int(type0)}, {int(type1)}"
                    )
                site0, site1 = m.wrap_objid[wrap:wrap + 2]
                if m.site_bodyid[site0] != m.site_bodyid[site1]:
                    tendons.append(tendon)
                    sites0.append(site0)
                    sites1.append(site1)
                    divisors.append(divisor)
        result = (active, np.asarray(tendons, dtype=np.int32), np.asarray(sites0, dtype=np.int32),
                  np.asarray(sites1, dtype=np.int32), np.asarray(divisors, dtype=m.dtype))
        for array in result:
            array.flags.writeable = False
        return result

    return m.cache(("tendon_bias", "tables"), build)
