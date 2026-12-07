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
from pyomo.contrib.gdpopt.util import time_code
from pyomo.environ import (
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
from pyomo.opt.results.container import undefined

ipopt_available = SolverFactory('ipopt').available(exception_flag=False)


def _build_three_disjunct_nonlinear_gdp(sense=minimize):
    """Ordered 3-disjunct nonlinear GDP (minimize: 9, 4, 1; maximize: 1, 4, 9)."""
    m = ConcreteModel()
    m.x = Var(bounds=(0.0, 20.0), initialize=5.0)
    m.d1 = Disjunct()
    m.d1.c = Constraint(expr=m.x**2 >= 81.0 if sense is minimize else m.x**2 <= 1.0)
    m.d2 = Disjunct()
    m.d2.c = Constraint(expr=m.x**2 >= 16.0 if sense is minimize else m.x**2 <= 16.0)
    m.d3 = Disjunct()
    m.d3.c = Constraint(expr=m.x**2 >= 1.0 if sense is minimize else m.x**2 <= 81.0)
    m.disj = Disjunction(expr=[m.d1, m.d2, m.d3])
    m.obj = Objective(expr=m.x, sense=sense)
    return m


class _BadStatusOnD1Solver:
    """Stand-in solver mimicking legacy IPOPT bad-status load failure on d1."""

    def available(self, exception_flag=True):
        return True

    def solve(self, subproblem, **kwargs):
        if value(subproblem.d1.binary_indicator_var) > 0.5:
            raise ValueError(
                'Cannot load a SolverResults object with bad status: error'
            )
        res = SolverResults()
        res.solver.status = SolverStatus.ok
        res.solver.termination_condition = tc.optimal
        # Leave problem.upper_bound unset like legacy direct IPOPT
        if value(subproblem.d2.binary_indicator_var) > 0.5:
            subproblem.x.set_value(4.0)
        else:
            subproblem.x.set_value(1.0)
        return res


class TestLDSDADirectSolverCompat(unittest.TestCase):
    _bad_status_solver_name = '_gdpopt_test_ldsda_bad_status_solver'

    @classmethod
    def setUpClass(cls):
        SolverFactory.register(
            cls._bad_status_solver_name,
            doc='Test solver raising bad-status ValueError on d1',
        )(_BadStatusOnD1Solver)

    @classmethod
    def tearDownClass(cls):
        SolverFactory.unregister(cls._bad_status_solver_name)

    @unittest.skipUnless(ipopt_available, 'Ipopt not available')
    def test_ldsda_direct_ipopt_solves_minimize_and_maximize(self):
        # Direct legacy IPOPT loads primal values without populating
        # SolverResults.problem.upper_bound / lower_bound.
        m_min = _build_three_disjunct_nonlinear_gdp(sense=minimize)
        res_min = SolverFactory('gdpopt.ldsda').solve(
            m_min,
            minlp_solver='ipopt',
            starting_point=[1],
            disjunction_list=[m_min.disj],
            direction_norm='L2',
        )
        self.assertAlmostEqual(value(m_min.x), 1.0, places=5)
        self.assertAlmostEqual(res_min.problem.upper_bound, 1.0, places=5)
        self.assertAlmostEqual(value(m_min.d3.indicator_var), 1.0)

        m_max = _build_three_disjunct_nonlinear_gdp(sense=maximize)
        res_max = SolverFactory('gdpopt.ldsda').solve(
            m_max,
            minlp_solver='ipopt',
            starting_point=[1],
            disjunction_list=[m_max.disj],
            direction_norm='L2',
        )
        self.assertAlmostEqual(value(m_max.x), 9.0, places=5)
        self.assertAlmostEqual(res_max.problem.lower_bound, 9.0, places=5)
        self.assertAlmostEqual(value(m_max.d3.indicator_var), 1.0)

    def test_ldsda_survives_bad_status_load_error_on_infeasible_neighbor(self):
        m = _build_three_disjunct_nonlinear_gdp(sense=minimize)
        SolverFactory('gdpopt.ldsda').solve(
            m,
            minlp_solver=self._bad_status_solver_name,
            starting_point=[2],
            disjunction_list=[m.disj],
            direction_norm='L2',
        )

        self.assertAlmostEqual(value(m.x), 1.0, places=6)
        self.assertAlmostEqual(value(m.d3.indicator_var), 1.0)

    def test_ldsda_reraises_unrelated_value_error(self):
        solver_name = '_gdpopt_test_ldsda_unrelated_value_error_solver'

        class _UnrelatedValueErrorSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, subproblem, **kwargs):
                raise ValueError('unrelated solver failure')

        SolverFactory.register(solver_name)(_UnrelatedValueErrorSolver)
        try:
            m = _build_three_disjunct_nonlinear_gdp(sense=minimize)
            with self.assertRaisesRegex(ValueError, 'unrelated solver failure'):
                SolverFactory('gdpopt.ldsda').solve(
                    m,
                    minlp_solver=solver_name,
                    starting_point=[2],
                    disjunction_list=[m.disj],
                    direction_norm='L2',
                )
        finally:
            SolverFactory.unregister(solver_name)

    def _make_ldsda_handler_fixture(self, sense=minimize):
        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        solver.timing = Bunch(main_timer_start_time=0.0)
        solver.iteration = 1
        solver.log_formatter = (
            '{:>9} | {:>15} | {:>20} | {:>11.5f} | {:>11.5f} | {:>7.2%} | {:>7.2f} {}'
        )
        solver.LB = float('-inf')
        solver.UB = float('inf')
        solver.pyomo_results = SolverResults()
        solver.pyomo_results.problem.sense = sense
        solver.original_util_block = SimpleNamespace(name='_gdpopt_util')
        incumbent_updates = []
        solver.update_incumbent = incumbent_updates.append
        return solver, config, incumbent_updates

    def test_handle_subproblem_result_falls_back_to_active_objective(self):
        for sense, expected in ((minimize, 3.0), (maximize, 7.0)):
            for bound_val in ('unset', None, float('nan'), undefined):
                sub = ConcreteModel()
                sub.x = Var(bounds=(0, 10), initialize=expected)
                sub.c = Constraint(expr=sub.x == expected)
                sub.obj = Objective(expr=sub.x, sense=sense)

                solver, config, incumbent_updates = self._make_ldsda_handler_fixture(
                    sense=sense
                )

                res = SolverResults()
                res.solver.status = SolverStatus.ok
                res.solver.termination_condition = tc.optimal
                if bound_val != 'unset':
                    if sense is minimize:
                        res.problem.upper_bound = bound_val
                    else:
                        res.problem.lower_bound = bound_val
                improved = solver._handle_subproblem_result(
                    res, sub, (1,), config, SearchPhase.INITIAL
                )
                self.assertTrue(improved)
                self.assertAlmostEqual(solver.primal_bound(), expected)
                self.assertEqual(len(incumbent_updates), 1)

    def test_handle_subproblem_result_does_not_fallback_on_limit_exits(self):
        for term_cond in (
            tc.feasible,
            tc.maxTimeLimit,
            tc.maxIterations,
            tc.maxEvaluations,
        ):
            sub = ConcreteModel()
            sub.x = Var(bounds=(0, 10), initialize=0.0)
            sub.c = Constraint(expr=sub.x >= 5.0)
            sub.obj = Objective(expr=sub.x, sense=minimize)

            solver, config, incumbent_updates = self._make_ldsda_handler_fixture(
                sense=minimize
            )
            solver.UB = 10.0

            for bound_val in (float('inf'), None, float('-inf'), undefined):
                res = SolverResults()
                res.solver.status = SolverStatus.ok
                res.solver.termination_condition = term_cond
                res.problem.upper_bound = bound_val
                improved = solver._handle_subproblem_result(
                    res, sub, (2,), config, SearchPhase.NEIGHBOR
                )
                self.assertFalse(improved)
                self.assertEqual(solver.UB, 10.0)
                self.assertEqual(len(incumbent_updates), 0)

    def test_handle_subproblem_result_clears_optimistic_nonfinite_bound_if_obj_none(
        self,
    ):
        for sense, bad_bound in ((minimize, float('-inf')), (maximize, float('inf'))):
            sub = ConcreteModel()
            sub.x = Var(bounds=(0, 10))  # uninitialized
            sub.obj = Objective(expr=sub.x, sense=sense)

            solver, config, incumbent_updates = self._make_ldsda_handler_fixture(
                sense=sense
            )
            res = SolverResults()
            res.solver.status = SolverStatus.ok
            res.solver.termination_condition = tc.optimal
            if sense is minimize:
                res.problem.upper_bound = bad_bound
            else:
                res.problem.lower_bound = bad_bound

            improved = solver._handle_subproblem_result(
                res, sub, (1,), config, SearchPhase.INITIAL
            )
            self.assertFalse(improved)
            self.assertEqual(len(incumbent_updates), 0)

    @unittest.skipUnless(ipopt_available, 'Ipopt not available')
    def test_ldsda_ipopt_max_iter_zero_does_not_accept_infeasible_iterate(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0.0, 20.0), initialize=0.0)
        m.y = Var(bounds=(0.0, 20.0), initialize=0.0)
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=(m.x - 5.0) ** 2 + (m.y - 5.0) ** 2 <= 1.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x + m.y >= 15.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x + m.y, sense=minimize)

        res = SolverFactory('gdpopt.ldsda').solve(
            m,
            minlp_solver='ipopt',
            minlp_solver_args={'options': {'max_iter': 0}},
            starting_point=[1],
            disjunction_list=[m.disj],
            direction_norm='L2',
        )
        self.assertEqual(res.problem.upper_bound, float('inf'))

    def test_neighbor_and_line_search_stop_when_time_limit_reached(self):
        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        config.time_limit = 1.0
        solver.timing = Bunch(main_timer_start_time=0.0)
        solver.current_point = (0, 0)
        solver.directions = [(1, 0), (0, 1), (-1, 0)]
        solver.best_direction = (1, 0)
        solver._time_limit_reached = False

        solve_calls = []

        def _always_valid(pt):
            return True

        def _record_solve(pt, search_type, cfg):
            solve_calls.append((pt, search_type))
            return True, 1.0

        solver._check_valid_neighbor = _always_valid
        solver._solve_GDP_subproblem = _record_solve

        # Trigger time limit immediately before the second neighbor
        limit_checks = iter([False, True])
        solver.reached_time_limit = lambda cfg: next(limit_checks)
        solver.neighbor_search(config)
        self.assertEqual(solve_calls, [((1, 0), SearchPhase.NEIGHBOR)])
        self.assertTrue(solver._time_limit_reached)

        # Trigger time limit immediately during line search
        solve_calls.clear()
        solver._time_limit_reached = False
        solver.reached_time_limit = lambda cfg: True
        solver.line_search(config)
        self.assertEqual(solve_calls, [])
        self.assertTrue(solver._time_limit_reached)

    def test_mid_loop_time_limit_propagates_to_solve_results_without_phantom_iter(self):
        solver_name = '_gdpopt_test_ldsda_slow_solver'
        import time

        class _SlowSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, subproblem, **kwargs):
                time.sleep(0.06)
                res = SolverResults()
                res.solver.status = SolverStatus.ok
                res.solver.termination_condition = tc.optimal
                if value(subproblem.d1.binary_indicator_var) > 0.5:
                    subproblem.x.set_value(9.0)
                elif value(subproblem.d2.binary_indicator_var) > 0.5:
                    subproblem.x.set_value(4.0)
                else:
                    subproblem.x.set_value(1.0)
                return res

        SolverFactory.register(solver_name)(_SlowSolver)
        try:
            m = _build_three_disjunct_nonlinear_gdp(sense=minimize)
            res = SolverFactory('gdpopt.ldsda').solve(
                m,
                minlp_solver=solver_name,
                starting_point=[2],
                disjunction_list=[m.disj],
                direction_norm='L2',
                time_limit=0.10,
                iterlim=2,
            )
        finally:
            SolverFactory.unregister(solver_name)

        self.assertEqual(res.solver.termination_condition, tc.maxTimeLimit)
        self.assertEqual(res.solver.iterations, 1)

    def test_gams_add_options_not_mutated_in_place(self):
        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        config.time_limit = 60
        config.minlp_solver = 'gams'
        user_add_options = ['option optcr=0;']
        config.minlp_solver_args = {'add_options': user_add_options}

        with time_code(solver.timing, 'total', is_main_timer=True):
            for _ in range(2):
                solver_args = solver._prepare_subproblem_solver_args(config)
                self.assertEqual(len(solver_args['add_options']), 2)
                self.assertEqual(solver_args['add_options'][0], 'option optcr=0;')
                self.assertRegex(solver_args['add_options'][1], r'^option reslim=.+;$')

            # Explicit add_options=None is handled safely
            config.minlp_solver_args = {'add_options': None}
            solver_args_none = solver._prepare_subproblem_solver_args(config)
            self.assertEqual(len(solver_args_none['add_options']), 1)
            self.assertRegex(solver_args_none['add_options'][0], r'^option reslim=.+;$')

        self.assertEqual(user_add_options, ['option optcr=0;'])


if __name__ == '__main__':
    unittest.main()
