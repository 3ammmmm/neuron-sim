"""Model-only Pluecker ray/triangle coefficients, independent of the NumPy reference."""

import numpy as np


def _mesh_triangles(m, mesh_id):
    if mesh_id < 0 or mesh_id >= m.nmesh:
        raise IndexError("mesh_id out of range")
    start = m.mesh_faceadr[mesh_id]
    stop = m.mesh_faceadr[mesh_id + 1] if mesh_id + 1 < m.nmesh else m.nmeshface
    return m.mesh_vert[m.mesh_vertadr[mesh_id] + m.mesh_face[start:stop]]


def mesh_coef(m, mesh_id):
    """Cached read-only (10,5*T) table in model precision, in raw face order.

    Features are [vec(3), cross(pnt,vec)(3), pnt(3), 1]. Reshape their
    matrix product to (...,T,5): each face gives [edge01, edge12, edge20,
    numerator, denominator]. For edge a->b the function is
    dot(vec,cross(a,b)) + dot(cross(pnt,vec),b-a), i.e.
    dot(vec,cross(a-pnt,b-pnt)). All three edges must have the same weak
    sign. Reject abs(denominator) < 1e-15 and negative numerator/denominator;
    otherwise the quotient is t in pnt+t*vec. Zero edges include boundaries.
    Empty meshes give (10,0). No pose transform or convex hull is involved.
    """
    def build():
        vert = _mesh_triangles(m, mesh_id)
        following = np.roll(vert, -1, axis=1)
        normal = np.cross(vert[:, 0] - vert[:, 2], vert[:, 1] - vert[:, 2])
        coef = np.zeros((10, len(vert), 5), dtype=m.dtype)
        coef[:3, :, :3] = np.cross(vert, following).transpose(2, 0, 1)
        coef[3:6, :, :3] = (following - vert).transpose(2, 0, 1)
        coef[6:9, :, 3] = -normal.T
        coef[9, :, 3] = np.sum(vert[:, 2] * normal, axis=-1)
        coef[:3, :, 4] = normal.T
        coef = coef.reshape(10, -1)
        coef.flags.writeable = False
        return coef

    return m.cache(("ray_mesh.mesh_coef", mesh_id), build)
