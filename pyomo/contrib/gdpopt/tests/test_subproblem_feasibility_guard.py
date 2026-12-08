# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the BSD License.
# ____________________________________________________________________________________

from types import SimpleNamespace

from pyomo.common.collections import Bunch
import pyomo.common.unittest as unittest
from pyomo.contrib.gdpopt.ldsda import GDP_LDSDA_Solver, SearchPhase
from pyomo.contrib.gdpopt.ric import GDP_RIC_Solver
from pyomo.contrib.gdpopt.solve_subproblem import process_nonlinear_problem_results
from pyomo.contrib.gdpopt.util import is_feasible
from pyomo.environ import (
    Binary,
    ConcreteModel,
    Constraint,
    Objective,
    SolverFactory,
    TransformationFactory,
    Var,
    maximize,
    minimize,
    value,
)
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition as tc

glpk_available = SolverFactory('glpk').available(exception_flag=False)
ipopt_available = SolverFactory('ipopt').available(exception_flag=False)


def _make_results(
    term_cond, *, status=SolverStatus.ok, upper_bound=None, lower_bound=None, msg=None
):
    res = SolverResults()
    res.solver.status = status
    res.solver.termination_condition = term_cond
    if msg is not None:
        res.solver.message = msg
    if upper_bound is not None:
        res.problem.upper_bound = upper_bound
    if lower_bound is not None:
        res.problem.lower_bound = lower_bound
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


class _DegradedSubproblemSolver:
    """Stand-in NLP solver reproducing an infeasible square-problem exit on d2."""

    def __enter__(self):
        return self

    def __exit__(self, t, v, tb):
        pass

    def available(self, exception_flag=True):
        return True

    def solve(self, model, **kwds):
        if model.d1.active:
            model.x.set_value(10.0)
            model.y.set_value(0.0)
            return _make_results(tc.optimal, msg='Optimal Solution Found')
        # Simulate IPOPT exiting restoration on infeasible d2 with a
        # spuriously lower objective (0.75 < 10.0; both constraints violated)
        model.x.set_value(0.75)
        model.y.set_value(0.75)
        return _make_results(
            tc.optimal, msg='Ipopt 3.14.16: Found feasible point for square problem.'
        )


class TestGDPoptSubproblemFeasibilityGuard(unittest.TestCase):
    _degraded_solver_name = '_gdpopt_test_degraded_nlp_solver'

    @classmethod
    def setUpClass(cls):
        SolverFactory.register(
            cls._degraded_solver_name,
            doc='Test solver returning an infeasible square-problem exit on d2',
        )(_DegradedSubproblemSolver)

    @classmethod
    def tearDownClass(cls):
        SolverFactory.unregister(cls._degraded_solver_name)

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
        # still rejecting genuine bound violations (both positive and negative bounds)
        m3 = ConcreteModel()
        m3.x = Var(bounds=(-2.0, 2.0), initialize=2.0 + 1.9e-8)
        m3.c = Constraint(expr=m3.x <= 2.0 + 1e-7)
        self.assertTrue(is_feasible(m3, config))
        m3.x.set_value(2.0 + 1e-6)
        self.assertFalse(is_feasible(m3, config))
        m3.x.set_value(-2.0 - 1.9e-8)
        self.assertTrue(is_feasible(m3, config))
        m3.x.set_value(-2.0 - 1e-6)
        self.assertFalse(is_feasible(m3, config))

        # Non-finite values (NaN / Inf), ZeroDivisionError, uninitialized
        # active-objective vars, and fractional integer/binary vars -> False
        m_nan = ConcreteModel()
        m_nan.x = Var(bounds=(0, 10), initialize=float('nan'))
        m_nan.c = Constraint(expr=m_nan.x == 5.0)
        self.assertFalse(is_feasible(m_nan, config))

        m_inf = ConcreteModel()
        m_inf.x = Var(initialize=float('inf'))
        m_inf.c = Constraint(expr=m_inf.x >= 0.0)
        self.assertFalse(is_feasible(m_inf, config))

        m_div0 = ConcreteModel()
        m_div0.x = Var(bounds=(0, 10), initialize=0.0)
        m_div0.c = Constraint(expr=1.0 / m_div0.x <= 5.0)
        self.assertFalse(is_feasible(m_div0, config))

        m_obj = ConcreteModel()
        m_obj.x = Var(bounds=(0, 10), initialize=5.0)
        m_obj.y = Var(bounds=(0, 10))  # uninitialized, only in Objective
        m_obj.c = Constraint(expr=m_obj.x == 5.0)
        m_obj.obj = Objective(expr=m_obj.x + m_obj.y)
        self.assertFalse(is_feasible(m_obj, config))

        m_bin = ConcreteModel()
        m_bin.b = Var(domain=Binary, initialize=0.5)
        self.assertFalse(is_feasible(m_bin, config))
        m_bin.b.set_value(1.0)
        self.assertTrue(is_feasible(m_bin, config))
        m_bin.b.set_value(True)
        m_bin.c = Constraint(expr=m_bin.b == 1)
        self.assertTrue(is_feasible(m_bin, config))

        # Exact zero-tolerance boundary check (> vs >=)
        zero_cfg = GDP_RIC_Solver.CONFIG()
        zero_cfg.constraint_tolerance = 0.0
        zero_cfg.variable_tolerance = 0.0
        m_zero = ConcreteModel()
        m_zero.x = Var(bounds=(0.0, 5.0), initialize=5.0)
        m_zero.c = Constraint(expr=m_zero.x == 5.0)
        self.assertTrue(is_feasible(m_zero, zero_cfg))

    def test_process_nonlinear_problem_results_degraded_and_limit_checks(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=4.99)
        m.c = Constraint(expr=m.x == 5.0)
        config = GDP_RIC_Solver.CONFIG()

        # Clean optimal/ok exit passes through without re-checking tolerances
        self.assertIs(
            process_nonlinear_problem_results(
                _make_results(
                    tc.optimal, status=SolverStatus.ok, msg='Optimal Solution Found'
                ),
                m,
                'NLP',
                config,
            ),
            tc.optimal,
        )

        # Infeasible point (violation 1e-2 >> constraint_tolerance=1e-6) must
        # return tc.noSolution for:
        #  - square-problem restoration exits reported as optimal/ok
        #  - IPOPT "Solved To Acceptable Level." (ASL id=1 -> optimal/ok!)
        #  - warning-status optimal/locallyOptimal/globallyOptimal exits
        #  - tc.feasible, tc.maxIterations, tc.maxTimeLimit, tc.maxEvaluations
        cases = [
            _make_results(
                tc.optimal,
                status=SolverStatus.ok,
                msg='Ipopt 3.14.16: Found feasible point for square problem.',
            ),
            _make_results(
                tc.optimal,
                status=SolverStatus.ok,
                msg='Ipopt 3.14.16: Solved To Acceptable Level.',
            ),
            _make_results(
                tc.optimal, status=SolverStatus.warning, msg='Solver warning exit'
            ),
            _make_results(
                tc.locallyOptimal, status=SolverStatus.warning, msg='Local warning exit'
            ),
            _make_results(
                tc.globallyOptimal,
                status=SolverStatus.warning,
                msg='Global warning exit',
            ),
            _make_results(tc.feasible),
            _make_results(tc.maxIterations),
            _make_results(tc.maxTimeLimit),
            _make_results(tc.maxEvaluations),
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
                _make_results(
                    tc.optimal,
                    status=SolverStatus.ok,
                    msg='Ipopt 3.14.16: Solved To Acceptable Level.',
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
        self.assertIs(
            process_nonlinear_problem_results(
                _make_results(tc.maxEvaluations), m, 'NLP', config
            ),
            tc.feasible,
        )

    @unittest.skipUnless(ipopt_available, 'Ipopt not available')
    def test_live_ipopt_acceptable_level_infeasible_rejected(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=1.0)
        m.y = Var(bounds=(0, 10), initialize=1.0)
        m.c1 = Constraint(expr=m.x**2 + m.y**2 <= 2.0)
        m.c2 = Constraint(expr=m.x + m.y >= 2.005)
        m.obj = Objective(expr=m.x)
        res = SolverFactory('ipopt').solve(
            m,
            options={
                'OF_acceptable_iter': 1,
                'acceptable_tol': 1e2,
                'acceptable_dual_inf_tol': 1e10,
                'acceptable_compl_inf_tol': 1e2,
            },
        )
        self.assertEqual(res.solver.termination_condition, tc.optimal)
        self.assertIn('solved to acceptable level', str(res.solver.message).lower())
        config = GDP_RIC_Solver.CONFIG()
        out = process_nonlinear_problem_results(res, m, 'NLP', config)
        self.assertIs(out, tc.noSolution)

    def test_enumerate_ignores_stale_var_on_deactivated_disjunct(self):
        solver_name = '_gdpopt_test_stale_deactivated_disjunct_solver'

        class _StaleDisjunctSolver:
            def __enter__(self):
                return self

            def __exit__(self, t, v, tb):
                pass

            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                if model.d1.active:
                    model.d1.z1.set_value(-5.0)
                    model.x.set_value(1.0)
                    return _make_results(tc.maxIterations)
                model.x.set_value(5.0)
                model.d2.z2.set_value(5.0)
                return _make_results(tc.feasible)

        SolverFactory.register(solver_name)(_StaleDisjunctSolver)
        try:
            m = ConcreteModel()
            m.x = Var(bounds=(0, 10), initialize=1.0)
            m.d1 = Disjunct()
            m.d1.z1 = Var(bounds=(0, 10))
            m.d1.c = Constraint(expr=m.d1.z1**2 == m.x**2)
            m.d2 = Disjunct()
            m.d2.z2 = Var(bounds=(0, 10))
            m.d2.c = Constraint(expr=m.d2.z2**2 == m.x**2)
            m.disj = Disjunction(expr=[m.d1, m.d2])
            m.obj = Objective(expr=m.x, sense=minimize)

            res = SolverFactory('gdpopt.enumerate').solve(m, nlp_solver=solver_name)
        finally:
            SolverFactory.unregister(solver_name)

        self.assertEqual(res.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(value(m.x), 5.0, places=6)
        self.assertAlmostEqual(value(m.d2.indicator_var), 1.0)

    def test_enumerate_preserves_valid_incumbent_when_solver_reports_infeasible_optimal(
        self,
    ):
        m = _build_two_disjunct_gdp()
        res = SolverFactory('gdpopt.enumerate').solve(
            m, nlp_solver=self._degraded_solver_name
        )

        self.assertEqual(res.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(value(m.x), 10.0, places=6)
        self.assertAlmostEqual(value(m.d1.indicator_var), 1.0)
        self.assertAlmostEqual(value(m.d2.indicator_var), 0.0)

    @unittest.skipUnless(glpk_available, 'GLPK not available')
    def test_ric_preserves_valid_incumbent_when_solver_reports_infeasible_optimal(self):
        m = _build_two_disjunct_gdp()
        res = SolverFactory('gdpopt.ric').solve(
            m, mip_solver='glpk', nlp_solver=self._degraded_solver_name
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
        solver.original_util_block = SimpleNamespace(name='_gdpopt_util')
        incumbent_updates = []
        solver.update_incumbent = incumbent_updates.append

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
                status=SolverStatus.ok,
                upper_bound=1.5,
                msg='Ipopt 3.14.16: Solved To Acceptable Level.',
            ),
            _make_results(
                tc.optimal,
                status=SolverStatus.warning,
                upper_bound=1.5,
                msg='Solver warning exit',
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
            self.assertEqual(len(incumbent_updates), 0)

        # Feasible point (x=5.0 < UB=10.0) should be accepted
        sub.x.set_value(5.0)
        res_ok = _make_results(tc.maxIterations, upper_bound=5.0)
        improved = solver._handle_subproblem_result(
            res_ok, sub, (1,), config, SearchPhase.NEIGHBOR
        )
        self.assertTrue(improved)
        self.assertAlmostEqual(solver.UB, 5.0)
        self.assertEqual(len(incumbent_updates), 1)

        # Maximize sense: rejects infeasible acceptable-level exit, accepts feasible
        sub_max = ConcreteModel()
        sub_max.x = Var(bounds=(0, 10), initialize=9.5)
        sub_max.c = Constraint(expr=sub_max.x <= 5.0)
        sub_max.obj = Objective(expr=sub_max.x, sense=maximize)
        solver_max = GDP_LDSDA_Solver()
        config_max = solver_max.CONFIG()
        solver_max.timing = Bunch(main_timer_start_time=0.0)
        solver_max.iteration = 1
        solver_max.log_formatter = solver.log_formatter
        solver_max.LB = 2.0
        solver_max.UB = float('inf')
        solver_max.pyomo_results = SolverResults()
        solver_max.pyomo_results.problem.sense = maximize
        solver_max.original_util_block = SimpleNamespace(name='_gdpopt_util')
        max_updates = []
        solver_max.update_incumbent = max_updates.append

        res_bad_max = _make_results(
            tc.optimal,
            status=SolverStatus.ok,
            lower_bound=9.5,
            msg='Ipopt 3.14.16: Solved To Acceptable Level.',
        )
        self.assertFalse(
            solver_max._handle_subproblem_result(
                res_bad_max, sub_max, (1,), config_max, SearchPhase.NEIGHBOR
            )
        )
        self.assertEqual(solver_max.LB, 2.0)
        self.assertEqual(len(max_updates), 0)

        sub_max.x.set_value(5.0)
        res_good_max = _make_results(tc.maxEvaluations, lower_bound=5.0)
        self.assertTrue(
            solver_max._handle_subproblem_result(
                res_good_max, sub_max, (1,), config_max, SearchPhase.NEIGHBOR
            )
        )
        self.assertAlmostEqual(solver_max.LB, 5.0)
        self.assertEqual(len(max_updates), 1)


if __name__ == '__main__':
    unittest.main()
