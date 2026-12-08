# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Tests for tightening optimal continuous LP dual bounds in GDPopt."""

import pyomo.common.unittest as unittest
import pyomo.environ as pyo
from pyomo.contrib.gdpopt.loa import GDP_LOA_Solver
from pyomo.contrib.gdpopt.util import solve_continuous_problem
from pyomo.opt import SolverFactory, SolverResults, SolverStatus
from pyomo.opt import TerminationCondition as tc
from pyomo.opt.results.container import undefined


class TestGDPoptContinuousLPBounds(unittest.TestCase):
    def test_solve_continuous_problem_tightens_missing_optimal_lp_dual_bound(self):
        class _StubLPSolver:
            def __init__(self, status, term_cond, lb, ub, x_val):
                self._status = status
                self._term_cond = term_cond
                self._lb = lb
                self._ub = ub
                self._x_val = x_val

            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                model.x.set_value(self._x_val)
                res = SolverResults()
                res.solver.status = self._status
                res.solver.termination_condition = self._term_cond
                res.problem.lower_bound = self._lb
                res.problem.upper_bound = self._ub
                return res

        # Positive cases: optimal + ok (enum or JSON-roundtripped string 'ok')
        positive_cases = [
            ('min_nan_lb', pyo.minimize, SolverStatus.ok, float('nan'), 3.0, 3.0),
            ('min_zero_lb', pyo.minimize, SolverStatus.ok, 0.0, 3.0, 3.0),
            ('min_str_ok', pyo.minimize, 'ok', float('nan'), 3.0, 3.0),
            ('max_nan_ub', pyo.maximize, SolverStatus.ok, 5.0, float('nan'), 5.0),
            ('max_zero_ub', pyo.maximize, SolverStatus.ok, 5.0, 0.0, 5.0),
        ]
        for case_name, sense, status, res_lb, res_ub, expected in positive_cases:
            with self.subTest(case=case_name):
                solver_name = f'_test_gdpopt_cont_lp_{case_name}'
                SolverFactory.register(solver_name)(
                    lambda _s=status, _lb=res_lb, _ub=res_ub, _x=expected: _StubLPSolver(
                        _s, tc.optimal, _lb, _ub, _x
                    )
                )
                try:
                    m = pyo.ConcreteModel()
                    m.x = pyo.Var(bounds=(0, 10))
                    m.c = pyo.Constraint(expr=m.x >= 3)
                    m.obj = pyo.Objective(expr=m.x, sense=sense)

                    config = GDP_LOA_Solver.CONFIG()
                    config.mip_solver = solver_name
                    results = solve_continuous_problem(m, config)
                    self.assertAlmostEqual(
                        results.problem.lower_bound, expected, places=6
                    )
                    self.assertAlmostEqual(
                        results.problem.upper_bound, expected, places=6
                    )
                finally:
                    SolverFactory.unregister(solver_name)

        # Negative / undefined cases: must not crash or overwrite dual bounds
        negative_cases = [
            (
                'min_undefined_ub',
                pyo.minimize,
                SolverStatus.ok,
                tc.optimal,
                0.0,
                undefined,
                0.0,
                undefined,
            ),
            (
                'max_undefined_lb',
                pyo.maximize,
                SolverStatus.ok,
                tc.optimal,
                undefined,
                10.0,
                undefined,
                10.0,
            ),
            (
                'min_max_time_limit',
                pyo.minimize,
                SolverStatus.ok,
                tc.maxTimeLimit,
                1.0,
                3.0,
                1.0,
                3.0,
            ),
            (
                'min_warning_status',
                pyo.minimize,
                SolverStatus.warning,
                tc.optimal,
                1.0,
                3.0,
                1.0,
                3.0,
            ),
        ]
        for (
            case_name,
            sense,
            status,
            term_cond,
            res_lb,
            res_ub,
            exp_lb,
            exp_ub,
        ) in negative_cases:
            with self.subTest(case=case_name):
                solver_name = f'_test_gdpopt_cont_lp_{case_name}'
                SolverFactory.register(solver_name)(
                    lambda _s=status, _tc=term_cond, _lb=res_lb, _ub=res_ub: _StubLPSolver(
                        _s, _tc, _lb, _ub, 3.0
                    )
                )
                try:
                    m = pyo.ConcreteModel()
                    m.x = pyo.Var(bounds=(0, 10))
                    m.c = pyo.Constraint(expr=m.x >= 3)
                    m.obj = pyo.Objective(expr=m.x, sense=sense)

                    config = GDP_LOA_Solver.CONFIG()
                    config.mip_solver = solver_name
                    results = solve_continuous_problem(m, config)
                    self.assertEqual(results.problem.lower_bound, exp_lb)
                    self.assertEqual(results.problem.upper_bound, exp_ub)
                finally:
                    SolverFactory.unregister(solver_name)

    @unittest.skipUnless(
        SolverFactory('gams').available(exception_flag=False)
        and SolverFactory('gams').license_is_valid(),
        'GAMS solver is not available',
    )
    def test_gams_continuous_lp_dual_bounds_live(self):
        gams_subsolvers = ['cbc']
        gams_version = SolverFactory('gams').version()
        if gams_version and gams_version >= (39, 0, 0):
            gams_subsolvers.append('highs')

        probe = pyo.ConcreteModel()
        probe.x = pyo.Var(bounds=(0, 1))
        probe.o = pyo.Objective(expr=probe.x)
        try:
            probe_res = SolverFactory('gams').solve(
                probe, solver='cplex', load_solutions=False
            )
            if (
                probe_res.solver.status == SolverStatus.ok
                and probe_res.solver.termination_condition == tc.optimal
            ):
                gams_subsolvers.append('cplex')
        except Exception:
            pass

        for subsolver in gams_subsolvers:
            for sense, expected in ((pyo.minimize, 3.0), (pyo.maximize, 10.0)):
                with self.subTest(gams_subsolver=subsolver, sense=sense):
                    mlp = pyo.ConcreteModel()
                    mlp.x = pyo.Var(bounds=(0, 10))
                    mlp.c = pyo.Constraint(expr=mlp.x >= 3)
                    mlp.obj = pyo.Objective(expr=mlp.x, sense=sense)

                    res = SolverFactory('gdpopt.loa').solve(
                        mlp, mip_solver='gams', mip_solver_args={'solver': subsolver}
                    )
                    self.assertAlmostEqual(res.problem.lower_bound, expected, places=5)
                    self.assertAlmostEqual(res.problem.upper_bound, expected, places=5)
                    self.assertAlmostEqual(pyo.value(mlp.x), expected, places=5)


if __name__ == '__main__':
    unittest.main()
