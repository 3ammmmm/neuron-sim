"""Pixel centres are integer (column, row), with top left (0, 0).

For local unit (x,y,-z), project to centre + f*(x,-y)/(z+xi).
Pinhole: xi=0, f=H/(2 tan(fovy/2)), z>0, closed sensor rectangle.
Fisheye: unified spherical model, f=xi*min(W,H)/2, 0.5<=xi<=1.
The closed front hemisphere maps monotonically onto the inscribed disk:
r=f*sin(theta)/(cos(theta)+xi), stereographic at xi=1. At the axis r=0.
For normalized image displacement (u,v) with v up, s=u*u+v*v,
lambda=(xi+sqrt(1+(1-xi*xi)*s))/(1+s); local ray=(lambda*u,
lambda*v,xi-lambda). Invalid queries return false and zero payloads.
"""

from dataclasses import dataclass, replace

import numpy as np

from neuron_sim.types import Binding

STAGES = ('mj_kinematics', 'mj_camlight')
BINDING = Binding('camera_lens', ('cam_xpos', 'cam_xmat', 'pixels'), ('ray_pnt', 'ray_vec', 'valid'))
PROJECT = Binding('camera_project', ('cam_xpos', 'cam_xmat', 'points'), ('pixels', 'valid'))


@dataclass(frozen=True)
class Lens:
    kind: str = 'pinhole'
    xi: float = 0.

    def __post_init__(self):
        if not isinstance(self.kind, str):
            raise TypeError('kind must be a string')
        if isinstance(self.xi, (bool, np.bool_)) or not isinstance(self.xi, (float, int, np.floating, np.integer)):
            raise TypeError('xi must be a real scalar')
        if not ((self.kind == 'pinhole' and self.xi == 0) or (self.kind == 'fisheye' and .5 <= self.xi <= 1)):
            raise ValueError('expected pinhole xi=0 or fisheye xi in [0.5, 1]')


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    focal: float
    xi: float


@dataclass(frozen=True)
class Query:
    cam_xpos: np.ndarray
    cam_xmat: np.ndarray
    pixels: np.ndarray | None = None
    points: np.ndarray | None = None
    valid: np.ndarray | None = None
    ray_pnt: np.ndarray | None = None
    ray_vec: np.ndarray | None = None

    @property
    def dtype(self):
        return self.cam_xpos.dtype

    @property
    def nenv(self):
        return len(self.cam_xpos)

    def replace(self, **fields):
        return replace(self, **fields)
