import numpy as np
import pytest

from bikewheelcalc import LoadCase, LoadCaseSolver, ModeMatrix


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
