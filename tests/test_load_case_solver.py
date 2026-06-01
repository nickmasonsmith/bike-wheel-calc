import numpy as np
import pytest

from bikewheelcalc import BicycleWheel, Hub, LoadCase, LoadCaseSolver, ModeMatrix, PointLoad, Rim


def build_ring_no_spokes():
    'Return a wheel which approximates a ring with unit radius and no spokes.'

    wheel = BicycleWheel()
    wheel.hub = Hub(diameter=0.050, width=0.)
    wheel.rim = Rim(radius=1., area=1e-6,
                    I_lat=1e-9, I_rad=1e-9, J_tor=1e-9, I_warp=0.0,
                    young_mod=1e9, shear_mod=1e9)

    wheel.lace_radial(n_spokes=4, diameter=1e-9, young_mod=1e9, offset=0.)

    for spoke in wheel.spokes:
        spoke.tension = 1e-9

    return wheel


def test_point_load_solver_matches_modematrix(std_ncross):
    'LoadCaseSolver should match direct ModeMatrix solve for rim displacement.'

    wheel = std_ncross(3)
    wheel.apply_tension(800.)

    solver = LoadCaseSolver(wheel, N=12, smeared_spokes=False,
                            rim_tension=True, spoke_tension=True, r0=True)
    load_case = LoadCase.point_load(theta=np.pi/6,
                                    force=[120., 500., 25., 10.])
    response = solver.solve(load_case)

    mm = ModeMatrix(wheel, N=12)
    stiffness = (mm.K_rim(tension=True, r0=True) +
                 mm.K_spk(tension=True, smeared_spokes=False))
    force_vector = mm.F_ext(np.pi/6, [120., 500., 25., 10.])
    mode_coefficients = np.linalg.solve(stiffness, force_vector)

    theta = np.array([0., np.pi/3, 2*np.pi/3])

    assert np.allclose(response.rim_def_lat(theta),
                       mm.rim_def_lat(theta, mode_coefficients))
    assert np.allclose(response.rim_def_rad(theta),
                       mm.rim_def_rad(theta, mode_coefficients))
    assert np.allclose(response.rim_def_tan(theta),
                       mm.rim_def_tan(theta, mode_coefficients))
    assert np.allclose(response.rim_def_rot(theta),
                       mm.rim_def_rot(theta, mode_coefficients))
    assert np.allclose(response.rim_displacement(theta, component='rotation'),
                       response.rim_def_rot(theta))


def test_point_load_requires_four_force_components():
    'Point-load validation should fail clearly when the force shape is wrong.'

    with pytest.raises(ValueError,
                       match='four components: lateral, radial, tangential, and twist'):
        LoadCase.point_load(theta=0., force=[1., 2., 3.])


def test_rim_displacement_rejects_unknown_component(std_ncross):
    'SolvedLoadCase should reject unknown displacement component names.'

    wheel = std_ncross(0)
    wheel.apply_tension(100.)

    response = LoadCaseSolver(wheel, N=6).solve(
        LoadCase.point_load(theta=0., force=[1., 0., 0., 0.])
    )

    with pytest.raises(ValueError, match='Unknown displacement component'):
        response.rim_displacement(0., component='axial')


def test_solved_load_case_exposes_in_plane_internal_forces():
    'Solved load cases should expose in-plane internal-force recovery.'

    wheel = build_ring_no_spokes()
    response = LoadCaseSolver(wheel, N=128, smeared_spokes=False,
                              rim_tension=False, spoke_tension=True, r0=False).solve(
        LoadCase([
            PointLoad(theta=0., force=[0., 1., 0., 0.]),
            PointLoad(theta=np.pi, force=[0., 1., 0., 0.]),
        ])
    )

    assert np.allclose(response.normal_force([np.pi/2, 3*np.pi/2]), -0.5, rtol=1e-3)
    assert np.allclose(response.shear_force_rad([np.pi/2, 3*np.pi/2]), 0.)
    assert np.allclose(response.moment_rad(np.pi/2), 0.5 - 1./np.pi, rtol=1e-3)
    assert np.allclose(response.internal_force(np.pi/4, component='moment_rad'),
                       np.cos(np.pi/4)/2 - 1./np.pi, rtol=1e-3)


def test_solved_load_case_exposes_out_of_plane_internal_forces():
    'Solved load cases should expose out-of-plane moment and shear recovery.'

    wheel = build_ring_no_spokes()
    response = LoadCaseSolver(wheel, N=128, smeared_spokes=True,
                              rim_tension=False, spoke_tension=True, r0=False).solve(
        LoadCase([
            PointLoad(theta=0., force=[1., 0., 0., 0.]),
            PointLoad(theta=np.pi, force=[1., 0., 0., 0.]),
            PointLoad(theta=np.pi/2, force=[-1., 0., 0., 0.]),
            PointLoad(theta=3*np.pi/2, force=[-1., 0., 0., 0.]),
        ])
    )

    nodes = [0., np.pi/2, np.pi, 3*np.pi/2]
    antinodes = [np.pi/4, 3*np.pi/4, 5*np.pi/4, 7*np.pi/4]

    assert np.allclose(response.moment_lat(nodes), [-0.5, 0.5, -0.5, 0.5], rtol=2)
    assert np.allclose(response.moment_tor(nodes), 0.)
    assert np.allclose(response.shear_force_lat(antinodes), [-0.5, 0.5, -0.5, 0.5],
                       rtol=1e-2)


def test_internal_force_rejects_unknown_component(std_ncross):
    'SolvedLoadCase should reject unknown internal-force component names.'

    wheel = std_ncross(0)
    wheel.apply_tension(100.)

    response = LoadCaseSolver(wheel, N=6).solve(
        LoadCase.point_load(theta=0., force=[1., 0., 0., 0.])
    )

    with pytest.raises(ValueError, match='Unknown internal-force component'):
        response.internal_force(0., component='bending')
