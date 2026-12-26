"""The path tracing switch of the render topic: ``Options.pathtrace``, its checks, the frames term that
``PathTrace(every=N)`` adds, the public names and what attach refuses or keeps.

The ``'pathtrace'`` query itself is tested with its glue module in ``tests/render/wiring/test_pathtrace.py``.
"""

import dataclasses

import pytest

import neuron_sim as ns
from neuron_sim.ops.operator import Use
from neuron_sim.render import solver
from neuron_sim.render.pathtrace.pathtrace_frames.host import Frames
from neuron_sim.render.pathtrace.pathtrace_scene import static
from neuron_sim.render.solver import Options
from neuron_sim.render.wiring import pathtrace as wiring_pathtrace
from neuron_sim.sim import Sim

# A heightfield in group 3, where models keep collision geoms. The path tracer cannot render heightfields: it
# refuses the model when group 3 is visible and accepts it under the default visual groups.
HFIELD = '''<mujoco><option gravity="0 0 0"/>
    <asset><hfield name="ground" size="1 1 .1 .1" nrow="2" ncol="2"/></asset>
    <worldbody>
    <camera pos="0 0 3" resolution="4 3"/>
    <geom name="terrain" type="hfield" hfield="ground" group="3" contype="0" conaffinity="0"/>
    <body pos="0 0 1"><joint type="slide" axis="0 0 1"/><geom type="sphere" size=".1"/></body>
    </worldbody></mujoco>'''

# A lit sphere under one camera: the smallest model the path tracer accepts.
SPHERE = '''<mujoco><option gravity="0 0 0"/>
    <worldbody>
    <light pos="0 0 3"/>
    <camera pos="0 0 3" resolution="4 3"/>
    <body><joint type="slide" axis="1 0 0"/><geom type="sphere" size=".5"/></body>
    </worldbody></mujoco>'''


@pytest.mark.parametrize('fields', [{}, {'lighting': True}, {'shadows': True}, {'poses': True},
                                    {'poses': True, 'lighting': True}, {'poses': True, 'shadows': True}])
def test_options_accept_pathtrace_with_every_combination(fields):
    chosen = static.PathTrace(spp=2, bounces=1)
    options = Options(pathtrace=chosen, **fields)
    assert options.pathtrace is chosen
    assert options._selected() == Options(**fields)._selected()


def test_options_default_has_no_pathtrace():
    assert Options().pathtrace is None


@pytest.mark.parametrize('value', [{'spp': 4}, static.PathMaterial(), 16, 'pathtrace'])
def test_options_refuse_other_values(value):
    with pytest.raises(ValueError, match='pathtrace is a PathTrace'):
        Options(pathtrace=value)


NAMES = ('PathTrace', 'PathMaterial', 'PathLight', 'PathEnvironment', 'PathImage', 'Denoise')


@pytest.mark.parametrize('name', NAMES)
def test_public_names(name):
    assert getattr(ns.render, name) is getattr(static, name)
    assert getattr(solver, name) is getattr(static, name)
    assert name in ns.render.__all__
    assert name in solver.__all__


def test_options_every_appends_the_frames_term():
    options = Options(pathtrace=static.PathTrace(every=2))
    assert options.terms == ('pathtrace_frames',)
    assert Options(pathtrace=static.PathTrace(every=1), lighting=True).terms == ('pathtrace_frames',)


def test_options_every_keeps_given_terms_in_order():
    options = Options(lighting=True, terms=('depth_fog',), pathtrace=static.PathTrace(every=3))
    assert options.terms == ('depth_fog', 'pathtrace_frames')
    # a term list given as a list is stored as a tuple with the term appended
    assert Options(lighting=True, terms=['depth_fog'], pathtrace=static.PathTrace(every=3)).terms == \
        ('depth_fog', 'pathtrace_frames')


@pytest.mark.parametrize('term', ['pathtrace_frames', Use('pathtrace_frames')])
def test_options_every_does_not_repeat_a_named_term(term):
    options = Options(terms=(term,), pathtrace=static.PathTrace(every=2))
    assert options.terms == (term,)


@pytest.mark.parametrize('pathtrace', [None, static.PathTrace(), static.PathTrace(every=0, spp=2)])
def test_options_without_every_add_no_term(pathtrace):
    assert Options(pathtrace=pathtrace).terms == ()


@pytest.mark.parametrize('pathtrace', [None, static.PathTrace()])
@pytest.mark.parametrize('term', ['pathtrace_frames', Use('pathtrace_frames')])
def test_options_refuse_the_frames_term_without_every(pathtrace, term):
    with pytest.raises(ValueError, match='pathtrace_frames.*every=N'):
        Options(terms=(term,), pathtrace=pathtrace)


def test_options_copy_without_every_drops_the_added_term():
    options = Options(lighting=True, terms=('depth_fog',), pathtrace=static.PathTrace(every=3))
    plain = dataclasses.replace(options, pathtrace=static.PathTrace())
    assert plain.terms == ('depth_fog',)
    assert dataclasses.replace(options, pathtrace=dataclasses.replace(options.pathtrace, every=0)).terms == \
        ('depth_fog',)
    assert dataclasses.replace(options, pathtrace=None).terms == ('depth_fog',)
    # a copy that keeps every keeps the term once; switching every back on adds it again
    assert dataclasses.replace(options, exposure=1.0).terms == ('depth_fog', 'pathtrace_frames')
    assert dataclasses.replace(plain, pathtrace=static.PathTrace(every=2)).terms == ('depth_fog', 'pathtrace_frames')


@pytest.mark.parametrize('term', ['pathtrace_frames', Use('pathtrace_frames')])
def test_options_copy_without_every_refuses_a_named_term(term):
    options = Options(terms=(term,), pathtrace=static.PathTrace(every=2))
    with pytest.raises(ValueError, match='pathtrace_frames.*every=N'):
        dataclasses.replace(options, pathtrace=static.PathTrace())


def test_frames_row():
    stage = solver.OPERATORS['pathtrace_frames']
    assert stage.mode == 'after'
    assert stage.entry is wiring_pathtrace.frame
    # the poses are read inside the entry, on due steps only
    assert dict(stage.reads) == {'sim': 'sim', 'device': 'device'}
    assert not stage.writes and not stage.constants


def test_attach_keeps_a_frame_store():
    sim = Sim(SPHERE, nenv=1, device='reference')
    chosen = static.PathTrace(spp=1, bounces=0, every=2)
    sim.attach(Options(pathtrace=chosen))
    frames = sim.solver('render').pathtrace
    assert isinstance(frames, Frames)
    assert frames.settings is chosen and frames.every == 2
    assert frames.count == 0 and frames.frame == 0 and frames.latest is None
    assert [term[1] for term in sim._terms] == ['pathtrace_frames']


def test_attach_without_pathtrace_keeps_an_empty_store():
    sim = Sim(SPHERE, nenv=1, device='reference')
    sim.attach(Options())
    frames = sim.solver('render').pathtrace
    assert frames.settings is None and frames.every == 0
    assert sim._terms == ()


def test_attach_refuses_visible_heightfields():
    sim = Sim(HFIELD, nenv=1, device='reference')
    with pytest.raises(NotImplementedError, match='heightfield.*terrain'):
        sim.attach(Options(pathtrace=static.PathTrace(geomgroup=None)))
    with pytest.raises(KeyError):
        sim.solver('render')


def test_attach_hides_collision_groups_by_default():
    sim = Sim(HFIELD, nenv=1, device='reference')
    chosen = static.PathTrace()
    assert chosen.geomgroup == static.VISUAL_GROUPS == (True, True, True, False, False, False)
    sim.attach(Options(pathtrace=chosen))
    assert sim.solver('render').options.pathtrace is chosen


def test_attach_accepts_heightfields_in_hidden_groups():
    sim = Sim(HFIELD, nenv=1, device='reference')
    chosen = static.PathTrace(geomgroup=(1, 1, 1, 0, 1, 1))
    sim.attach(Options(pathtrace=chosen))
    assert sim.solver('render').options.pathtrace is chosen


def test_attach_without_pathtrace_ignores_heightfields():
    sim = Sim(HFIELD, nenv=1, device='reference')
    sim.attach(Options())
    assert sim.solver('render').options.pathtrace is None

