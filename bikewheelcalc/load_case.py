'Public load-case seam built on top of the modal wheel solver.'

import numpy as np

from .mode_matrix import ModeMatrix


class PointLoad:
    'Point load applied to the rim at one angular position.'

    def __init__(self, theta, force):
        force = np.asarray(force, dtype=float).reshape(-1)

        if force.shape != (4,):
            raise ValueError(
                'Point loads must define four components: lateral, radial, '
                'tangential, and twist.'
            )

        self.theta = float(theta)
        self.force = force


class LoadCase:
    'One or more point loads that should be solved together.'

    def __init__(self, point_loads=None, spoke_adjustments=None):
        if point_loads is None:
            point_loads = []

        self.point_loads = [self._coerce_point_load(load) for load in point_loads]
        self.spoke_adjustments = self._coerce_spoke_adjustments(spoke_adjustments)

        if len(self.point_loads) == 0 and self.spoke_adjustments is None:
            raise ValueError(
                'Load cases must include at least one point load or spoke adjustment.'
            )

    @classmethod
    def point_load(cls, theta, force):
        'Build a load case from one point load.'

        return cls(point_loads=[PointLoad(theta=theta, force=force)])

    @staticmethod
    def _coerce_point_load(load):
        if isinstance(load, PointLoad):
            return load

        raise TypeError('LoadCase point_loads must contain PointLoad objects.')

    @staticmethod
    def _coerce_spoke_adjustments(spoke_adjustments):
        if spoke_adjustments is None:
            return None

        return np.asarray(spoke_adjustments, dtype=float).reshape(-1)


class SolvedLoadCase:
    'Solved load case that exposes wheel response queries.'

    _COMPONENT_METHODS = {
        'lateral': 'rim_def_lat',
        'radial': 'rim_def_rad',
        'tangential': 'rim_def_tan',
        'twist': 'rim_def_rot',
        'rotation': 'rim_def_rot',
    }

    def __init__(self, load_case, mode_matrix, mode_coefficients,
                 spoke_adjustments=None):
        self.load_case = load_case
        self._mode_matrix = mode_matrix
        self._mode_coefficients = mode_coefficients
        self._spoke_adjustments = spoke_adjustments

    def rim_displacement(self, theta, component='lateral'):
        'Return one rim displacement component from the solved response.'

        if component not in self._COMPONENT_METHODS:
            raise ValueError(
                'Unknown displacement component: {:s}. Choose one of {:s}.'
                .format(component, ', '.join(sorted(self._COMPONENT_METHODS.keys())))
            )

        method = getattr(self._mode_matrix, self._COMPONENT_METHODS[component])
        return method(theta, self._mode_coefficients)

    def rim_def_lat(self, theta):
        'Return lateral rim displacement.'

        return self.rim_displacement(theta, component='lateral')

    def rim_def_rad(self, theta):
        'Return radial rim displacement.'

        return self.rim_displacement(theta, component='radial')

    def rim_def_tan(self, theta):
        'Return tangential rim displacement.'

        return self.rim_displacement(theta, component='tangential')

    def rim_def_rot(self, theta):
        'Return rim twist.'

        return self.rim_displacement(theta, component='twist')

    def spoke_tension_change(self):
        'Return spoke tension change for the solved load case.'

        return self._mode_matrix.spoke_tension_change(
            self._mode_coefficients,
            a=self._spoke_adjustments
        )


class LoadCaseSolver:
    'Solve wheel response for public load-case inputs.'

    def __init__(self, wheel, N=24, smeared_spokes=False,
                 rim_tension=True, spoke_tension=True, r0=True):
        self.wheel = wheel
        self.n_modes = N
        self.smeared_spokes = smeared_spokes
        self.rim_tension = rim_tension
        self.spoke_tension = spoke_tension
        self.r0 = r0

    def solve(self, load_case):
        'Solve one load case and return a queryable response.'

        if not isinstance(load_case, LoadCase):
            raise TypeError('LoadCaseSolver.solve expects a LoadCase instance.')

        mm = ModeMatrix(self.wheel, N=self.n_modes)
        stiffness = (mm.K_rim(tension=self.rim_tension, r0=self.r0) +
                     mm.K_spk(tension=self.spoke_tension,
                              smeared_spokes=self.smeared_spokes))

        force_vector = np.zeros(4 + 8*self.n_modes)

        for point_load in load_case.point_loads:
            force_vector = force_vector + mm.F_ext(point_load.theta, point_load.force)

        spoke_adjustments = None
        if load_case.spoke_adjustments is not None:
            if len(load_case.spoke_adjustments) != len(self.wheel.spokes):
                raise ValueError(
                    'Spoke adjustment vectors must match the number of spokes '
                    'in the wheel.'
                )

            spoke_adjustments = load_case.spoke_adjustments
            force_vector = force_vector + mm.A_adj().dot(spoke_adjustments)

        mode_coefficients = np.linalg.solve(stiffness, force_vector)

        return SolvedLoadCase(load_case=load_case,
                              mode_matrix=mm,
                              mode_coefficients=mode_coefficients,
                              spoke_adjustments=spoke_adjustments)
