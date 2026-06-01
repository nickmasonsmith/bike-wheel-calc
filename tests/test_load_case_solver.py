import numpy as np
import pytest

from bikewheelcalc import LoadCase, LoadCaseSolver, ModeMatrix, PointLoad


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


def test_combined_load_case_matches_modematrix_for_spoke_response(std_ncross):
    'Combined rim loads and spoke adjustments should match direct ModeMatrix solve.'

    wheel = std_ncross(3)
    wheel.apply_tension(800.)

    adjustments = np.zeros(len(wheel.spokes))
    adjustments[2] = 0.001
    adjustments[11] = -0.0005

    load_case = LoadCase(
        point_loads=[
            PointLoad(theta=0., force=[0., 500., 0., 0.]),
            PointLoad(theta=np.pi/2, force=[100., 0., 0., 0.]),
        ],
        spoke_adjustments=adjustments,
    )
    response = LoadCaseSolver(wheel, N=12, smeared_spokes=False).solve(load_case)

    mm = ModeMatrix(wheel, N=12)
    stiffness = (mm.K_rim(tension=True, r0=True) +
                 mm.K_spk(tension=True, smeared_spokes=False))
    force_vector = (mm.F_ext(0., [0., 500., 0., 0.]) +
                    mm.F_ext(np.pi/2, [100., 0., 0., 0.]) +
                    mm.A_adj().dot(adjustments))
    mode_coefficients = np.linalg.solve(stiffness, force_vector)

    assert np.allclose(response.spoke_tension_change(),
                       mm.spoke_tension_change(mode_coefficients, adjustments))
    assert np.allclose(response.rim_def_rad(np.pi/4),
                       mm.rim_def_rad(np.pi/4, mode_coefficients))


def test_combined_load_case_rejects_empty_inputs():
    'Combined load cases should reject empty input.'

    with pytest.raises(ValueError,
                       match='at least one point load or spoke adjustment'):
        LoadCase()


def test_combined_load_case_rejects_wrong_adjustment_length(std_ncross):
    'Combined load cases should validate spoke-adjustment shape against the wheel.'

    wheel = std_ncross(0)
    wheel.apply_tension(100.)

    response_solver = LoadCaseSolver(wheel, N=6)
    load_case = LoadCase(spoke_adjustments=np.zeros(len(wheel.spokes) - 1))

    with pytest.raises(ValueError, match='must match the number of spokes'):
        response_solver.solve(load_case)
