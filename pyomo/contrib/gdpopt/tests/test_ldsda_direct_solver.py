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

ipopt_available = SolverFactory('ipopt').available(exception_flag=False)


def _build_three_disjunct_nonlinear_gdp(sense=minimize):
    """Ordered 3-disjunct nonlinear GDP: d1 -> x=9, d2 -> x=4, d3 -> x=1."""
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


class TestLDSDADirectSolverCompat(unittest.TestCase):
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

        class _FakeIpopt:
            def available(self, exception_flag=True):
                return True

            def solve(self, subproblem, **kwargs):
                # Neighbor 1 (d1 active): simulate IPOPT restoration failure
                # raising bad-status load ValueError with default load_solutions=True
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

        fake_solver = _FakeIpopt()
        with patch(
            'pyomo.contrib.gdpopt.ldsda.SolverFactory', return_value=fake_solver
        ):
            SolverFactory('gdpopt.ldsda').solve(
                m,
                minlp_solver='ipopt',
                starting_point=[2],
                disjunction_list=[m.disj],
                direction_norm='L2',
            )

        self.assertAlmostEqual(value(m.x), 1.0, places=6)
        self.assertAlmostEqual(value(m.d3.indicator_var), 1.0)

    def test_handle_subproblem_result_falls_back_to_active_objective(self):
        for sense, expected in ((minimize, 3.0), (maximize, 7.0)):
            sub = ConcreteModel()
            sub.x = Var(bounds=(0, 10), initialize=expected)
            sub.c = Constraint(expr=sub.x == expected)
            sub.obj = Objective(expr=sub.x, sense=sense)
            TransformationFactory('gdp.bigm').apply_to(sub)

            solver = GDP_LDSDA_Solver()
            config = solver.CONFIG()
            solver.timing = Bunch(main_timer_start_time=0.0)
            solver.iteration = 1
            solver.log_formatter = '{:>9} | {:>15} | {:>20} | {:>11.5f} | {:>11.5f} | {:>7.2%} | {:>7.2f} {}'
            solver.LB = float('-inf')
            solver.UB = float('inf')
            solver.pyomo_results = SolverResults()
            solver.pyomo_results.problem.sense = sense
            solver.original_util_block = MagicMock()
            solver.original_util_block.name = '_gdpopt_util'
            solver.update_incumbent = MagicMock()

            res = SolverResults()
            res.solver.status = SolverStatus.ok
            res.solver.termination_condition = tc.optimal
            # Explicitly leave problem.upper_bound and problem.lower_bound unset (None)
            improved = solver._handle_subproblem_result(
                res, sub, (1,), config, SearchPhase.INITIAL
            )
            self.assertTrue(improved)
            self.assertAlmostEqual(solver.primal_bound(), expected)
            solver.update_incumbent.assert_called_once()

    def test_neighbor_and_line_search_stop_when_time_limit_reached(self):
        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        config.time_limit = 1.0
        solver.timing = Bunch(main_timer_start_time=0.0)
        solver.current_point = (0, 0)
        solver.directions = [(1, 0), (0, 1), (-1, 0)]
        solver.best_direction = (1, 0)
        solver._check_valid_neighbor = MagicMock(return_value=True)
        solver._solve_GDP_subproblem = MagicMock(return_value=(True, 1.0))

        # Trigger time limit immediately before the second neighbor
        solver.reached_time_limit = MagicMock(side_effect=[False, True])
        solver.neighbor_search(config)
        self.assertEqual(solver._solve_GDP_subproblem.call_count, 1)

        # Trigger time limit immediately during line search
        solver._solve_GDP_subproblem.reset_mock()
        solver.reached_time_limit = MagicMock(side_effect=[True])
        solver.line_search(config)
        self.assertEqual(solver._solve_GDP_subproblem.call_count, 0)

    def test_gams_add_options_not_mutated_in_place(self):
        m = _build_three_disjunct_nonlinear_gdp(sense=minimize)
        user_add_options = ['option optcr=0;']
        seen_add_options = []

        class _FakeGams:
            def solve(self, subproblem, **kwargs):
                seen_add_options.append(list(kwargs.get('add_options', [])))
                subproblem.x.set_value(9.0)
                res = SolverResults()
                res.solver.status = SolverStatus.ok
                res.solver.termination_condition = tc.optimal
                res.problem.upper_bound = 9.0
                return res

        with patch(
            'pyomo.contrib.gdpopt.ldsda.SolverFactory', return_value=_FakeGams()
        ):
            SolverFactory('gdpopt.ldsda').solve(
                m,
                minlp_solver='gams',
                minlp_solver_args={'add_options': user_add_options},
                starting_point=[1],
                disjunction_list=[m.disj],
                time_limit=60,
                iterlim=0,
            )
        self.assertEqual(user_add_options, ['option optcr=0;'])
        self.assertEqual(len(seen_add_options), 1)
        self.assertEqual(len(seen_add_options[0]), 2)


if __name__ == '__main__':
    unittest.main()
