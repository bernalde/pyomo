# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the BSD License.
# ____________________________________________________________________________________

from unittest.mock import MagicMock, patch

from pyomo.common.collections import Bunch
import pyomo.common.unittest as unittest
from pyomo.contrib.gdpopt.ldsda import GDP_LDSDA_Solver, SearchPhase
from pyomo.contrib.gdpopt.ric import GDP_RIC_Solver
from pyomo.contrib.gdpopt.solve_subproblem import process_nonlinear_problem_results
from pyomo.contrib.gdpopt.util import is_feasible
from pyomo.environ import (
    ConcreteModel,
    Constraint,
    Objective,
    SolverFactory,
    TransformationFactory,
    Var,
    minimize,
    value,
)
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition as tc

glpk_available = SolverFactory('glpk').available(exception_flag=False)


def _make_results(term_cond, *, status=SolverStatus.ok, upper_bound=None, msg=None):
    res = SolverResults()
    res.solver.status = status
    res.solver.termination_condition = term_cond
    if msg is not None:
        res.solver.message = msg
    if upper_bound is not None:
        res.problem.upper_bound = upper_bound
    return res


def _build_two_disjunct_gdp():
    """GDP where d1 is feasible at x=10 and d2 is nonlinearly infeasible past FBBT.

    In d2, x * y == 1 and x**2 + y**2 <= 1 has no real solution (since
    x**2 + y**2 >= 2 * |x * y| = 2 > 1), yet interval propagation over
    [-1, 1]^2 cannot tighten bounds or detect infeasibility, so the subproblem
    always reaches the NLP solver.
    """
    m = ConcreteModel()
    m.x = Var(bounds=(-1, 20), initialize=10.0)
    m.y = Var(bounds=(-1, 20), initialize=0.0)
    m.d1 = Disjunct()
    m.d1.c_nl = Constraint(expr=m.x**2 >= 100.0)
    m.d1.c_lb = Constraint(expr=m.x >= 0.0)
    m.d2 = Disjunct()
    m.d2.c_prod = Constraint(expr=m.x * m.y == 1.0)
    m.d2.c_norm = Constraint(expr=m.x**2 + m.y**2 <= 1.0)
    m.disj = Disjunction(expr=[m.d1, m.d2])
    m.obj = Objective(expr=m.x, sense=minimize)
    return m


class TestGDPoptSubproblemFeasibilityGuard(unittest.TestCase):
    def test_is_feasible_handles_uninitialized_vars(self):
        config = GDP_RIC_Solver.CONFIG()

        # Uninitialized variable referenced by an active constraint is infeasible
        m1 = ConcreteModel()
        m1.x = Var(bounds=(0, 10))
        m1.c = Constraint(expr=m1.x == 5.0)
        self.assertFalse(is_feasible(m1, config))

        # Uninitialized variable NOT referenced in any active constraint (e.g.,
        # only used in a deactivated disjunct) should not fail feasibility check
        m2 = ConcreteModel()
        m2.x = Var(bounds=(0, 10), initialize=5.0)
        m2.unused_other_disjunct_var = Var(bounds=(0, 10))
        m2.c = Constraint(expr=m2.x == 5.0)
        self.assertTrue(is_feasible(m2, config))

        # Active constraint violated even when other vars are uninitialized -> False
        m2.x.set_value(4.0)
        self.assertFalse(is_feasible(m2, config))

        # Relative bound scaling accommodates interior-point bound relaxation
        # (e.g., IPOPT bound_relax_factor=1e-8 on ub=2 -> 2 + 1.9e-8), while
        # still rejecting genuine bound violations
        m3 = ConcreteModel()
        m3.x = Var(bounds=(0, 2.0), initialize=2.0 + 1.9e-8)
        m3.c = Constraint(expr=m3.x <= 2.0 + 1e-7)
        self.assertTrue(is_feasible(m3, config))
        m3.x.set_value(2.0 + 1e-6)
        self.assertFalse(is_feasible(m3, config))

    def test_process_nonlinear_problem_results_degraded_and_limit_checks(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=4.99)
        m.c = Constraint(expr=m.x == 5.0)
        config = GDP_RIC_Solver.CONFIG()

        # Infeasible point (violation 1e-2 >> constraint_tolerance=1e-6) must
        # return tc.noSolution for:
        #  - square-problem restoration exits reported as optimal/ok
        #  - warning-status optimal exits (e.g., AMPL 100..199 "Solved to Acceptable Level")
        #  - tc.feasible
        #  - tc.maxIterations (previously returned boolean False) & tc.maxTimeLimit
        cases = [
            _make_results(
                tc.optimal,
                status=SolverStatus.ok,
                msg='Ipopt 3.14.16: Found feasible point for square problem.',
            ),
            _make_results(
                tc.optimal,
                status=SolverStatus.warning,
                msg='Ipopt 3.14.16: Solved To Acceptable Level.',
            ),
            _make_results(tc.feasible),
            _make_results(tc.maxIterations),
            _make_results(tc.maxTimeLimit),
        ]
        for res in cases:
            out = process_nonlinear_problem_results(res, m, 'NLP', config)
            self.assertIs(out, tc.noSolution)

        # Once feasible within tolerances, all of these succeed appropriately
        m.x.set_value(5.0)
        self.assertIs(
            process_nonlinear_problem_results(
                _make_results(
                    tc.optimal,
                    msg='Ipopt 3.14.16: Found feasible point for square problem.',
                ),
                m,
                'NLP',
                config,
            ),
            tc.optimal,
        )
        self.assertIs(
            process_nonlinear_problem_results(
                _make_results(tc.optimal, status=SolverStatus.warning), m, 'NLP', config
            ),
            tc.optimal,
        )
        self.assertIs(
            process_nonlinear_problem_results(
                _make_results(tc.feasible), m, 'NLP', config
            ),
            tc.feasible,
        )
        self.assertIs(
            process_nonlinear_problem_results(
                _make_results(tc.maxIterations), m, 'NLP', config
            ),
            tc.feasible,
        )
        self.assertIs(
            process_nonlinear_problem_results(
                _make_results(tc.maxTimeLimit), m, 'NLP', config
            ),
            tc.feasible,
        )

    def test_enumerate_preserves_valid_incumbent_when_solver_reports_infeasible_optimal(
        self,
    ):
        m = _build_two_disjunct_gdp()

        def fake_call_solver(model, solver, args, problem_type, timing, time_limit):
            if model.d1.active:
                model.x.set_value(10.0)
                model.y.set_value(0.0)
                return _make_results(tc.optimal, msg='Optimal Solution Found')
            # Simulate IPOPT exiting restoration on infeasible d2 with a
            # spuriously lower objective (0.75 < 10.0; both disks violated by 0.125)
            model.x.set_value(0.75)
            model.y.set_value(0.75)
            return _make_results(
                tc.optimal,
                msg='Ipopt 3.14.16: Found feasible point for square problem.',
            )

        with patch(
            'pyomo.contrib.gdpopt.solve_subproblem.configure_and_call_solver',
            side_effect=fake_call_solver,
        ):
            res = SolverFactory('gdpopt.enumerate').solve(m, nlp_solver='ipopt')

        self.assertEqual(res.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(value(m.x), 10.0, places=6)
        self.assertAlmostEqual(value(m.d1.indicator_var), 1.0)
        self.assertAlmostEqual(value(m.d2.indicator_var), 0.0)

    @unittest.skipUnless(glpk_available, 'GLPK not available')
    def test_ric_preserves_valid_incumbent_when_solver_reports_infeasible_optimal(self):
        m = _build_two_disjunct_gdp()

        def fake_call_solver(model, solver, args, problem_type, timing, time_limit):
            if model.d1.active:
                model.x.set_value(10.0)
                model.y.set_value(0.0)
                return _make_results(tc.optimal, msg='Optimal Solution Found')
            # Simulate IPOPT exiting restoration on infeasible d2 with lower objective 0.75
            model.x.set_value(0.75)
            model.y.set_value(0.75)
            return _make_results(
                tc.optimal,
                msg='Ipopt 3.14.16: Found feasible point for square problem.',
            )

        with patch(
            'pyomo.contrib.gdpopt.solve_subproblem.configure_and_call_solver',
            side_effect=fake_call_solver,
        ):
            res = SolverFactory('gdpopt.ric').solve(
                m, mip_solver='glpk', nlp_solver='ipopt'
            )

        self.assertEqual(res.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(value(m.x), 10.0, places=6)
        self.assertAlmostEqual(value(m.d1.indicator_var), 1.0)
        self.assertAlmostEqual(value(m.d2.indicator_var), 0.0)

    def test_ldsda_handle_subproblem_result_rejects_infeasible_incumbents(self):
        sub = ConcreteModel()
        sub.x = Var(bounds=(0, 10), initialize=1.5)
        sub.c = Constraint(expr=sub.x >= 5.0)
        sub.obj = Objective(expr=sub.x, sense=minimize)
        TransformationFactory('gdp.bigm').apply_to(sub)

        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        solver.timing = Bunch(main_timer_start_time=0.0)
        solver.iteration = 1
        solver.log_formatter = (
            '{:>9} | {:>15} | {:>20} | {:>11.5f} | {:>11.5f} | {:>7.2%} | {:>7.2f} {}'
        )
        solver.LB = float('-inf')
        solver.UB = 10.0
        solver.pyomo_results = SolverResults()
        solver.pyomo_results.problem.sense = minimize
        solver.original_util_block = MagicMock()
        solver.original_util_block.name = '_gdpopt_util'
        solver.update_incumbent = MagicMock()

        # Violates constraint by 3.5 >> constraint_tolerance=1e-6: must reject
        # for degraded optimal exits (warning / square problem), feasible, and
        # limit terminations (maxIterations/maxTimeLimit/maxEvaluations)
        bad_results = [
            _make_results(
                tc.optimal,
                status=SolverStatus.ok,
                upper_bound=1.5,
                msg='Ipopt 3.14.16: Found feasible point for square problem.',
            ),
            _make_results(
                tc.optimal,
                status=SolverStatus.warning,
                upper_bound=1.5,
                msg='Ipopt 3.14.16: Solved To Acceptable Level.',
            ),
            _make_results(tc.feasible, upper_bound=1.5),
            _make_results(tc.maxIterations, upper_bound=1.5),
            _make_results(tc.maxTimeLimit, upper_bound=1.5),
            _make_results(tc.maxEvaluations, upper_bound=1.5),
        ]
        for res in bad_results:
            improved = solver._handle_subproblem_result(
                res, sub, (1,), config, SearchPhase.NEIGHBOR
            )
            self.assertFalse(improved)
            self.assertEqual(solver.UB, 10.0)
            solver.update_incumbent.assert_not_called()

        # Feasible point (x=5.0 < UB=10.0) should be accepted
        sub.x.set_value(5.0)
        res_ok = _make_results(tc.maxIterations, upper_bound=5.0)
        improved = solver._handle_subproblem_result(
            res_ok, sub, (1,), config, SearchPhase.NEIGHBOR
        )
        self.assertTrue(improved)
        self.assertAlmostEqual(solver.UB, 5.0)
        solver.update_incumbent.assert_called_once()


if __name__ == '__main__':
    unittest.main()
