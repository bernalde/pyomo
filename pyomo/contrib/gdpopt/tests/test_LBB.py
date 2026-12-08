# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Tests for the Logic-based Branch and Bound solver plugin."""

from io import StringIO
import logging
from math import fabs
from os.path import abspath, dirname, join, normpath

import pyomo.common.unittest as unittest

from pyomo.common.fileutils import import_file
from pyomo.common.log import LoggingIntercept
from pyomo.common.tee import capture_output
import pyomo.contrib.gdpopt.tests.common_tests as ct
from pyomo.contrib.gdpopt.branch_and_bound import GDP_LBB_Solver
from pyomo.contrib.gdpopt.create_oa_subproblems import (
    add_algebraic_variable_list,
    add_util_block,
)
from pyomo.contrib.gdpopt.util import time_code
from pyomo.contrib.satsolver.satsolver import z3_available
from pyomo.environ import (
    Binary,
    Constraint,
    Param,
    SolverFactory,
    value,
    ConcreteModel,
    Var,
    Objective,
    maximize,
    minimize,
)
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import SolverResults, SolverStatus, TerminationCondition

currdir = dirname(abspath(__file__))
exdir = normpath(join(currdir, '..', '..', '..', '..', 'examples', 'gdp'))

minlp_solver = 'baron'
minlp_args = dict()
solver_available = SolverFactory(minlp_solver).available()
license_available = (
    SolverFactory(minlp_solver).license_is_valid() if solver_available else False
)


class TestGDPopt_LBB_TimeLimit(unittest.TestCase):
    """Tests for solver-independent LBB termination paths."""

    def test_time_limit_returns_pyomo_results_object(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 2))
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d1.c = Constraint(expr=m.x <= 0.5)
        m.d2.c = Constraint(expr=m.x >= 1.5)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x)

        results = SolverFactory('gdpopt.lbb').solve(m, time_limit=1e-6, tee=False)

        self.assertEqual(
            results.solver.termination_condition, TerminationCondition.maxTimeLimit
        )
        self.assertEqual(results.problem.lower_bound, float('-inf'))
        self.assertEqual(results.problem.upper_bound, float('inf'))

    def test_node_time_limit_does_not_accumulate_in_configured_gams_options(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 1))
        m.obj = Objective(expr=m.x)
        solver = GDP_LBB_Solver()
        config = solver.CONFIG()
        config.time_limit = 10
        config.minlp_solver = 'gams'
        config.minlp_solver_args = {'add_options': ['option optcr=0;']}
        config.relaxed_nlp_solver_args = {'add_options': ['option optca=0;']}
        config.mip_solver_args = {'add_options': ['option optcr=0.01;']}

        with time_code(solver.timing, 'total', is_main_timer=True):
            for mip_solver_opt, relaxed_solver in (
                (None, None),
                (None, 'gams'),
                ('gams', 'gams'),
            ):
                config.mip_solver = mip_solver_opt
                config.relaxed_nlp_solver = relaxed_solver
                # Two successive node solves expose accumulation of reslim options
                # if the configured add_options list is reused.
                for _ in range(2):
                    solver_name, solver_args = solver._get_rnGDP_subproblem_solver(
                        m, config, config.minlp_solver, config.minlp_solver_args
                    )
                    solver._apply_rnGDP_subproblem_time_limit(
                        solver_name, solver_args, config
                    )
                    self.assertEqual(len(solver_args['add_options']), 2)
                    self.assertRegex(
                        solver_args['add_options'][1], r'^option reslim=.+;$'
                    )

        self.assertEqual(config.minlp_solver_args['add_options'], ['option optcr=0;'])
        self.assertEqual(
            config.relaxed_nlp_solver_args['add_options'], ['option optca=0;']
        )
        self.assertEqual(config.mip_solver_args['add_options'], ['option optcr=0.01;'])

    def test_optimal_continuous_lp_node_tightens_missing_dual_bound(self):
        class _StubOptimalLPBoundSolver:
            def __init__(self, lb, ub, x_val):
                self._lb = lb
                self._ub = ub
                self._x_val = x_val

            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                model.x.set_value(self._x_val)
                res = SolverResults()
                res.solver.status = SolverStatus.ok
                res.solver.termination_condition = TerminationCondition.optimal
                res.problem.lower_bound = self._lb
                res.problem.upper_bound = self._ub
                return res

        cases = [
            ('min_nan_lb', minimize, float('nan'), 7.0, 7.0, 7.0),
            ('min_zero_lb', minimize, 0.0, 7.0, 7.0, 7.0),
            ('max_nan_ub', maximize, 4.0, float('nan'), 4.0, -4.0),
            ('max_zero_ub', maximize, 4.0, 0.0, 4.0, -4.0),
        ]
        for case_name, sense, res_lb, res_ub, x_val, expected_bound in cases:
            with self.subTest(case=case_name):
                solver_name = f'_test_lbb_lp_bound_{case_name}'

                def _factory(_lb=res_lb, _ub=res_ub, _x=x_val):
                    return _StubOptimalLPBoundSolver(_lb, _ub, _x)

                SolverFactory.register(solver_name)(_factory)
                try:
                    m = ConcreteModel()
                    m.x = Var(bounds=(0, 10))
                    m.c = Constraint(expr=m.x >= 4)
                    m.obj = Objective(expr=m.x, sense=sense)

                    lbb = GDP_LBB_Solver()
                    lbb.pyomo_results = SolverResults()
                    lbb.pyomo_results.problem.sense = sense
                    lbb.original_util_block = add_util_block(m)
                    add_algebraic_variable_list(lbb.original_util_block)

                    config = lbb.CONFIG()
                    config.mip_solver = solver_name
                    config.integer_tolerance = 1e-5
                    config.time_limit = None

                    lb, ub = lbb._solve_rnGDP_subproblem(m, config)
                    self.assertAlmostEqual(lb, expected_bound, places=6)
                    self.assertAlmostEqual(ub, expected_bound, places=6)
                    self.assertAlmostEqual(value(m.x), x_val, places=6)
                finally:
                    SolverFactory.unregister(solver_name)

        # Unfixed discrete variables (MILP with nonzero optimality gap) must
        # preserve the solver's dual bound rather than overwriting lb with ub.
        milp_solver_name = '_test_lbb_milp_gap_bound'
        SolverFactory.register(milp_solver_name)(
            lambda: _StubOptimalLPBoundSolver(5.0, 7.0, 7.0)
        )
        try:
            m = ConcreteModel()
            m.x = Var(bounds=(0, 10))
            m.y = Var(domain=Binary)
            m.c = Constraint(expr=m.x + m.y >= 1)
            m.obj = Objective(expr=m.x + m.y, sense=minimize)

            lbb = GDP_LBB_Solver()
            lbb.pyomo_results = SolverResults()
            lbb.pyomo_results.problem.sense = minimize
            lbb.original_util_block = add_util_block(m)
            add_algebraic_variable_list(lbb.original_util_block)

            config = lbb.CONFIG()
            config.mip_solver = milp_solver_name
            config.integer_tolerance = 1e-5
            config.time_limit = None

            lb, ub = lbb._solve_rnGDP_subproblem(m, config)
            self.assertAlmostEqual(lb, 5.0, places=6)
            self.assertAlmostEqual(ub, 7.0, places=6)
        finally:
            SolverFactory.unregister(milp_solver_name)


@unittest.skipUnless(
    SolverFactory('glpk').available(exception_flag=False)
    and SolverFactory('ipopt').available(exception_flag=False),
    "The LBB node dispatch tests require GLPK and Ipopt",
)
class TestGDPoptLBBNodeSolverDispatch(unittest.TestCase):
    def _make_lbb_solver(self, model):
        solver = GDP_LBB_Solver()
        solver.pyomo_results = SolverResults()
        solver.pyomo_results.problem.sense = minimize
        solver.original_util_block = add_util_block(model)
        add_algebraic_variable_list(solver.original_util_block)
        return solver

    def _make_config(self, solver, relaxed_nlp_solver=None):
        config = solver.CONFIG()
        config.minlp_solver = 'glpk'
        config.minlp_solver_args = dict(tee=True, options={'mipgap': 0.05})
        config.nlp_solver = 'sentinel_nlp'
        config.local_minlp_solver = 'glpk'
        config.local_minlp_solver_args = dict(tee=True, options={'mipgap': 0.1})
        config.relaxed_nlp_solver = relaxed_nlp_solver
        config.relaxed_nlp_solver_args = dict(
            tee=True, options={'tol': 1e-9, 'print_user_options': 'yes'}
        )
        config.integer_tolerance = 1e-5
        config.time_limit = None
        return config

    def _assert_ipopt_output(self, output):
        self.assertIn('This is Ipopt version', output)
        self.assertRegex(output, r'\btol\s*=\s*1e-09\s+yes')

    def _assert_glpk_output(self, output, mipgap):
        self.assertIn('GLPSOL--GLPK LP/MIP Solver', output)
        self.assertRegex(
            output, r'--mipgap\s+' + str(mipgap).replace('.', r'\.') + r'\b'
        )

    def _make_mixed_integer_model(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 2))
        m.y = Var(domain=Binary)
        # FBBT must leave y unfixed so this exercises mixed-integer dispatch.
        m.c = Constraint(expr=m.x + m.y >= 0.5)
        m.obj = Objective(expr=m.x + 0.75 * m.y)
        return m

    def test_continuous_node_subproblem_uses_relaxed_nlp_solver(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 2), initialize=1.5)
        m.obj = Objective(expr=(m.x - 1) ** 2)

        solver = self._make_lbb_solver(m)
        config = self._make_config(solver, relaxed_nlp_solver='ipopt')
        with capture_output() as output:
            solver._solve_rnGDP_subproblem(m, config)

        self._assert_ipopt_output(output.getvalue())
        self.assertAlmostEqual(value(m.x), 1.0, places=6)

    def test_continuous_node_subproblem_defaults_to_minlp_solver(self):
        m = ConcreteModel()
        m.x = Var(bounds=(1, 2))
        m.obj = Objective(expr=m.x)

        solver = self._make_lbb_solver(m)
        config = self._make_config(solver)
        with capture_output() as output:
            solver._solve_rnGDP_subproblem(m, config)

        self._assert_glpk_output(output.getvalue(), 0.05)
        self.assertAlmostEqual(value(m.x), 1.0)

    def test_mixed_integer_node_subproblem_uses_minlp_solver(self):
        m = self._make_mixed_integer_model()

        solver = self._make_lbb_solver(m)
        config = self._make_config(solver, relaxed_nlp_solver='ipopt')
        with capture_output() as output:
            solver._solve_rnGDP_subproblem(m, config)

        self._assert_glpk_output(output.getvalue(), 0.05)
        self.assertAlmostEqual(value(m.x), 0.5)
        self.assertAlmostEqual(value(m.y), 0.0)

    def test_continuous_local_node_subproblem_uses_relaxed_nlp_solver(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 2), initialize=1.5)
        m.obj = Objective(expr=(m.x - 1) ** 2)

        solver = self._make_lbb_solver(m)
        config = self._make_config(solver, relaxed_nlp_solver='ipopt')
        with capture_output() as output:
            solver._solve_local_rnGDP_subproblem(m, config)

        self._assert_ipopt_output(output.getvalue())
        self.assertAlmostEqual(value(m.x), 1.0, places=6)

    def test_continuous_local_node_subproblem_defaults_to_local_minlp_solver(self):
        m = ConcreteModel()
        m.x = Var(bounds=(1, 2))
        m.obj = Objective(expr=m.x)

        solver = self._make_lbb_solver(m)
        config = self._make_config(solver)
        with capture_output() as output:
            solver._solve_local_rnGDP_subproblem(m, config)

        self._assert_glpk_output(output.getvalue(), 0.1)
        self.assertAlmostEqual(value(m.x), 1.0)

    def test_mixed_integer_local_node_subproblem_uses_local_minlp_solver(self):
        m = self._make_mixed_integer_model()

        solver = self._make_lbb_solver(m)
        config = self._make_config(solver, relaxed_nlp_solver='ipopt')
        with capture_output() as output:
            solver._solve_local_rnGDP_subproblem(m, config)

        self._assert_glpk_output(output.getvalue(), 0.1)
        self.assertAlmostEqual(value(m.x), 0.5)
        self.assertAlmostEqual(value(m.y), 0.0)

    def test_fixed_discrete_node_subproblem_uses_relaxed_nlp_solver(self):
        for method in ('_solve_rnGDP_subproblem', '_solve_local_rnGDP_subproblem'):
            with self.subTest(method=method):
                m = ConcreteModel()
                m.x = Var(bounds=(0, 2), initialize=1.5)
                m.y = Var(domain=Binary, initialize=1)
                m.y.fix()
                m.obj = Objective(expr=(m.x - m.y) ** 2)

                solver = self._make_lbb_solver(m)
                config = self._make_config(solver, relaxed_nlp_solver='ipopt')
                with capture_output() as output:
                    getattr(solver, method)(m, config)

                self._assert_ipopt_output(output.getvalue())
                self.assertAlmostEqual(value(m.x), 1.0, places=6)

    def test_linear_mixed_integer_node_uses_mip_solver(self):
        for method in ('_solve_rnGDP_subproblem', '_solve_local_rnGDP_subproblem'):
            with self.subTest(method=method):
                m = self._make_mixed_integer_model()
                solver = self._make_lbb_solver(m)
                config = self._make_config(solver, relaxed_nlp_solver='ipopt')
                config.mip_solver = 'glpk'
                config.mip_solver_args = dict(tee=True, options={'mipgap': 0.02})
                config.minlp_solver = 'sentinel_minlp'
                config.local_minlp_solver = 'sentinel_local_minlp'

                with capture_output() as output:
                    getattr(solver, method)(m, config)

                self._assert_glpk_output(output.getvalue(), 0.02)
                self.assertAlmostEqual(value(m.x), 0.5)
                self.assertAlmostEqual(value(m.y), 0.0)

    def test_linear_continuous_node_uses_mip_solver(self):
        m = ConcreteModel()
        m.x = Var(bounds=(1, 2))
        m.obj = Objective(expr=m.x)

        solver = self._make_lbb_solver(m)
        config = self._make_config(solver, relaxed_nlp_solver='ipopt')
        config.mip_solver = 'glpk'
        config.mip_solver_args = dict(tee=True, options={'mipgap': 0.02})
        config.minlp_solver = 'sentinel_minlp'

        with capture_output() as output:
            solver._solve_rnGDP_subproblem(m, config)

        self._assert_glpk_output(output.getvalue(), 0.02)
        self.assertAlmostEqual(value(m.x), 1.0)

    def test_nonlinear_continuous_node_ignores_mip_solver(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 2), initialize=1.5)
        m.obj = Objective(expr=(m.x - 1) ** 2)

        solver = self._make_lbb_solver(m)
        config = self._make_config(solver, relaxed_nlp_solver='ipopt')
        config.mip_solver = 'glpk'
        config.mip_solver_args = dict(tee=True, options={'mipgap': 0.02})

        with capture_output() as output:
            solver._solve_rnGDP_subproblem(m, config)

        self._assert_ipopt_output(output.getvalue())
        self.assertAlmostEqual(value(m.x), 1.0, places=6)

    def test_linear_gdp_solve_uses_mip_solver_not_minlp_solver(self):
        for solve_local in (False, True):
            with self.subTest(solve_local_rnGDP=solve_local):
                m = ConcreteModel()
                m.x = Var(bounds=(0, 10))
                m.y = Var(bounds=(0, 10))
                m.d1 = Disjunct()
                m.d2 = Disjunct()
                m.d1.c = Constraint(expr=m.x + m.y <= 2)
                m.d2.c = Constraint(expr=m.x - m.y >= 1)
                m.disj = Disjunction(expr=[m.d1, m.d2])
                m.obj = Objective(expr=m.x + 2 * m.y, sense=maximize)

                results = SolverFactory('gdpopt.lbb').solve(
                    m,
                    solve_local_rnGDP=solve_local,
                    mip_solver='glpk',
                    minlp_solver='gams',
                    minlp_solver_args={'solver': 'dicopt'},
                    local_minlp_solver='gams',
                    local_minlp_solver_args={'solver': 'dicopt'},
                )

                self.assertEqual(
                    results.solver.termination_condition, TerminationCondition.optimal
                )
                self.assertAlmostEqual(results.problem.lower_bound, 28.0, places=5)
                self.assertAlmostEqual(results.problem.upper_bound, 28.0, places=5)
                self.assertAlmostEqual(value(m.x), 10.0, places=5)
                self.assertAlmostEqual(value(m.y), 9.0, places=5)
                self.assertAlmostEqual(value(m.obj), 28.0, places=5)

    def test_continuous_lp_with_lbb_handles_default_and_explicit_mip_solver(self):
        for label, solver_name, solve_kwargs in [
            ('lbb_default_mip_solver', 'gdpopt.lbb', dict(minlp_solver='glpk')),
            (
                'meta_lbb_default_mip_solver',
                'gdpopt',
                dict(algorithm='LBB', minlp_solver='glpk'),
            ),
            ('lbb_explicit_mip_solver', 'gdpopt.lbb', dict(mip_solver='glpk')),
        ]:
            with self.subTest(case=label):
                m = ConcreteModel()
                m.x = Var(bounds=(0, 10))
                m.c = Constraint(expr=m.x >= 3)
                m.obj = Objective(expr=m.x)

                results = SolverFactory(solver_name).solve(m, **solve_kwargs)
                self.assertAlmostEqual(results.problem.lower_bound, 3.0, places=5)
                self.assertAlmostEqual(results.problem.upper_bound, 3.0, places=5)
                self.assertAlmostEqual(value(m.x), 3.0, places=5)
                self.assertAlmostEqual(value(m.obj), 3.0, places=5)

    def test_zero_multiplied_nonlinear_node_not_dispatched_to_mip_solver(self):
        for case_name, make_model in [
            ('mutable_param_zero', lambda: self._make_zero_param_nonlinear_model()),
            ('fixed_var_zero', lambda: self._make_fixed_zero_nonlinear_model()),
        ]:
            with self.subTest(case=case_name):
                m = make_model()
                solver = self._make_lbb_solver(m)
                self.assertFalse(solver._is_linear_subproblem(m))

                config = self._make_config(solver, relaxed_nlp_solver='ipopt')
                config.mip_solver = 'glpk'
                config.mip_solver_args = dict(tee=True, options={'mipgap': 0.02})

                with capture_output() as output:
                    solver._solve_rnGDP_subproblem(m, config)

                self._assert_ipopt_output(output.getvalue())
                self.assertAlmostEqual(value(m.x), 1.0, places=5)

    def _make_zero_param_nonlinear_model(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=2.0)
        m.p0 = Param(initialize=0.0, mutable=True)
        m.c = Constraint(expr=m.p0 * m.x**2 + m.x >= 1)
        m.obj = Objective(expr=m.x)
        return m

    def _make_fixed_zero_nonlinear_model(self):
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=2.0)
        m.y = Var(domain=Binary, initialize=0)
        m.y.fix(0)
        m.c = Constraint(expr=m.y * m.x**2 + m.x >= 1)
        m.obj = Objective(expr=m.x)
        return m

    @unittest.skipUnless(
        SolverFactory('gams').available(exception_flag=False)
        and SolverFactory('gams').license_is_valid(),
        'GAMS solver is not available',
    )
    def test_linear_gdp_solve_with_gams_mip_solver(self):
        gams_subsolvers = ['cbc', 'cplex']
        gams_version = SolverFactory('gams').version()
        if gams_version and gams_version >= (39, 0, 0):
            gams_subsolvers.append('highs')
        for gams_subsolver in gams_subsolvers:
            with self.subTest(gams_subsolver=gams_subsolver):
                # Maximize linear GDP from Pyomo/pyomo#3952 (true opt = 28.0)
                m_max = ConcreteModel()
                m_max.x = Var(bounds=(0, 10))
                m_max.y = Var(bounds=(0, 10))
                m_max.d1 = Disjunct()
                m_max.d2 = Disjunct()
                m_max.d1.c = Constraint(expr=m_max.x + m_max.y <= 2)
                m_max.d2.c = Constraint(expr=m_max.x - m_max.y >= 1)
                m_max.disj = Disjunction(expr=[m_max.d1, m_max.d2])
                m_max.obj = Objective(expr=m_max.x + 2 * m_max.y, sense=maximize)

                res_max = SolverFactory('gdpopt.lbb').solve(
                    m_max,
                    mip_solver='gams',
                    mip_solver_args={'solver': gams_subsolver},
                    minlp_solver='gams',
                    minlp_solver_args={'solver': 'dicopt'},
                )
                self.assertEqual(
                    res_max.solver.termination_condition, TerminationCondition.optimal
                )
                self.assertAlmostEqual(res_max.problem.lower_bound, 28.0, places=5)
                self.assertAlmostEqual(res_max.problem.upper_bound, 28.0, places=5)
                self.assertAlmostEqual(value(m_max.obj), 28.0, places=5)

                # Minimize linear GDP (true opt = 6.0, d1 gives 7.0)
                m_min = ConcreteModel()
                m_min.x = Var(bounds=(0, 10))
                m_min.d1 = Disjunct()
                m_min.d2 = Disjunct()
                m_min.d1.c = Constraint(expr=m_min.x >= 7)
                m_min.d2.c = Constraint(expr=m_min.x >= 6)
                m_min.disj = Disjunction(expr=[m_min.d1, m_min.d2])
                m_min.obj = Objective(expr=m_min.x, sense=minimize)

                res_min = SolverFactory('gdpopt.lbb').solve(
                    m_min,
                    mip_solver='gams',
                    mip_solver_args={'solver': gams_subsolver},
                    minlp_solver='gams',
                    minlp_solver_args={'solver': 'dicopt'},
                )
                self.assertEqual(
                    res_min.solver.termination_condition, TerminationCondition.optimal
                )
                self.assertAlmostEqual(res_min.problem.lower_bound, 6.0, places=5)
                self.assertAlmostEqual(res_min.problem.upper_bound, 6.0, places=5)
                self.assertAlmostEqual(value(m_min.obj), 6.0, places=5)


@unittest.skipUnless(
    solver_available, "Required subsolver %s is not available" % (minlp_solver,)
)
class TestGDPopt_LBB(unittest.TestCase):
    """Tests for logic-based branch and bound."""

    def test_infeasible_GDP(self):
        """Test for infeasible GDP."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 2))
        m.d = Disjunction(expr=[[m.x**2 >= 3, m.x >= 3], [m.x**2 <= -1, m.x <= -1]])
        m.o = Objective(expr=m.x)
        result = SolverFactory('gdpopt.lbb').solve(
            m, tee=False, minlp_solver=minlp_solver, minlp_solver_args=minlp_args
        )
        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.infeasible
        )
        self.assertIsNone(m.x.value)
        self.assertIsNone(m.d.disjuncts[0].indicator_var.value)
        self.assertIsNone(m.d.disjuncts[1].indicator_var.value)

    @unittest.skipUnless(z3_available, "Z3 SAT solver is not available")
    def test_infeasible_GDP_check_sat(self):
        """Test for infeasible GDP with check_sat option True."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 2))
        m.d = Disjunction(expr=[[m.x**2 >= 3, m.x >= 3], [m.x**2 <= -1, m.x <= -1]])
        m.o = Objective(expr=m.x)
        output = StringIO()
        with LoggingIntercept(output, 'pyomo.contrib.gdpopt', logging.INFO):
            result = SolverFactory('gdpopt.lbb').solve(
                m,
                tee=False,
                check_sat=True,
                minlp_solver=minlp_solver,
                minlp_solver_args=minlp_args,
            )
        self.assertIn(
            "Root node is not satisfiable. Problem is infeasible.",
            output.getvalue().strip(),
        )

        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.infeasible
        )
        self.assertIsNone(m.x.value)
        self.assertIsNone(m.d.disjuncts[0].indicator_var.value)
        self.assertIsNone(m.d.disjuncts[1].indicator_var.value)

    # This should work--see issue #2483
    # def test_fix_all_but_one_disjunct(self):
    #     m = ConcreteModel()
    #     m.x = Var(bounds=(0, 3))
    #     m.d = Disjunction(expr=[
    #         [m.x ** 2 >= 3, m.x >= 3],
    #         [m.x ** 2 <= -1, m.x <= -1]])
    #     m.o = Objective(expr=m.x)
    #     m.d.disjuncts[1].indicator_var.fix(False)
    #     result = SolverFactory('gdpopt.lbb').solve(
    #         m, tee=True,
    #         minlp_solver=minlp_solver,
    #         minlp_solver_args=minlp_args,
    #     )
    #     self.assertEqual(result.solver.termination_condition,
    #                      TerminationCondition.optimal)
    #     self.assertAlmostEqual(value(m.x), 3)
    #     self.assertTrue(value(m.d.disjuncts[0].indicator_var))
    #     self.assertFalse(value(m.d.disjuncts[1].indicator_var))

    @unittest.skipUnless(license_available, "Problem is too big for unlicensed BARON.")
    def test_LBB_8PP(self):
        """Test the logic-based branch and bound algorithm."""
        exfile = import_file(join(exdir, 'eight_process', 'eight_proc_model.py'))
        eight_process = exfile.build_eight_process_flowsheet()
        results = SolverFactory('gdpopt.lbb').solve(
            eight_process,
            tee=False,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
        )
        ct.check_8PP_solution(self, eight_process, results)

    @unittest.skipUnless(license_available, "Problem is too big for unlicensed BARON.")
    def test_LBB_8PP_max(self):
        """Test the logic-based branch and bound algorithm."""
        exfile = import_file(join(exdir, 'eight_process', 'eight_proc_model.py'))
        eight_process = exfile.build_eight_process_flowsheet()
        obj = next(eight_process.component_data_objects(Objective, active=True))
        obj.sense = maximize
        obj.set_value(-1 * obj.expr)
        SolverFactory('gdpopt.lbb').solve(
            eight_process,
            tee=False,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
        )
        self.assertAlmostEqual(value(eight_process.profit.expr), -68, places=1)

    @unittest.skipUnless(license_available, "Problem is too big for unlicensed BARON.")
    def test_LBB_strip_pack(self):
        """Test logic-based branch and bound with strip packing."""
        exfile = import_file(join(exdir, 'strip_packing', 'strip_packing_concrete.py'))
        strip_pack = exfile.build_rect_strip_packing_model()
        SolverFactory('gdpopt.lbb').solve(
            strip_pack,
            tee=False,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
        )
        self.assertTrue(fabs(value(strip_pack.total_length.expr) - 11) <= 1e-2)

    @unittest.skipUnless(license_available, "Problem is too big for unlicensed BARON.")
    @unittest.pytest.mark.expensive
    def test_LBB_constrained_layout(self):
        """Test LBB with constrained layout."""
        exfile = import_file(join(exdir, 'constrained_layout', 'cons_layout_model.py'))
        cons_layout = exfile.build_constrained_layout_model()
        SolverFactory('gdpopt.lbb').solve(
            cons_layout,
            tee=False,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
        )
        objective_value = value(cons_layout.min_dist_cost.expr)
        self.assertTrue(
            fabs(objective_value - 41573) <= 200,
            "Objective value of %s instead of 41573" % objective_value,
        )

    def test_LBB_ex_633_trespalacios(self):
        """Test LBB with Francisco thesis example."""
        exfile = import_file(join(exdir, 'small_lit', 'ex_633_trespalacios.py'))
        model = exfile.build_simple_nonconvex_gdp()
        SolverFactory('gdpopt.lbb').solve(
            model, tee=False, minlp_solver=minlp_solver, minlp_solver_args=minlp_args
        )
        objective_value = value(model.obj.expr)
        self.assertAlmostEqual(objective_value, 4.46, 2)

    @unittest.skipUnless(license_available, "Problem is too big for unlicensed BARON.")
    @unittest.skipUnless(
        SolverFactory('bonmin').available(exception_flag=False),
        "Bonmin is not available",
    )
    def test_LBB_8PP_with_screening(self):
        """Test the logic-based branch and bound algorithm."""
        exfile = import_file(join(exdir, 'eight_process', 'eight_proc_model.py'))
        eight_process = exfile.build_eight_process_flowsheet()
        results = SolverFactory('gdpopt.lbb').solve(
            eight_process,
            tee=False,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
            solve_local_rnGDP=True,
            local_minlp_solver='bonmin',
            local_minlp_solver_args={},
        )
        ct.check_8PP_solution(self, eight_process, results)


@unittest.skipUnless(
    solver_available, "Required subsolver %s is not available" % (minlp_solver,)
)
@unittest.skipUnless(z3_available, "Z3 SAT solver is not available.")
class TestGDPopt_LBB_Z3(unittest.TestCase):
    """Tests for logic-based branch and bound with Z3 SAT solver integration."""

    def test_infeasible_GDP(self):
        """Test for infeasible GDP."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 2))
        m.d = Disjunction(expr=[[m.x**2 >= 3, m.x >= 3], [m.x**2 <= -1, m.x <= -1]])
        m.o = Objective(expr=m.x)
        result = SolverFactory('gdpopt.lbb').solve(
            m, tee=False, minlp_solver=minlp_solver, minlp_solver_args=minlp_args
        )
        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.infeasible
        )
        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.infeasible
        )
        self.assertIsNone(m.x.value)
        self.assertIsNone(m.d.disjuncts[0].indicator_var.value)
        self.assertIsNone(m.d.disjuncts[1].indicator_var.value)

    @unittest.skipUnless(license_available, "Problem is too big for unlicensed BARON.")
    def test_LBB_8PP(self):
        """Test the logic-based branch and bound algorithm."""
        exfile = import_file(join(exdir, 'eight_process', 'eight_proc_model.py'))
        eight_process = exfile.build_eight_process_flowsheet()
        results = SolverFactory('gdpopt.lbb').solve(
            eight_process,
            tee=False,
            check_sat=True,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
        )
        ct.check_8PP_solution(self, eight_process, results)

    @unittest.skipUnless(license_available, "Problem is too big for unlicensed BARON.")
    def test_LBB_strip_pack(self):
        """Test logic-based branch and bound with strip packing."""
        exfile = import_file(join(exdir, 'strip_packing', 'strip_packing_concrete.py'))
        strip_pack = exfile.build_rect_strip_packing_model()
        SolverFactory('gdpopt.lbb').solve(
            strip_pack,
            tee=False,
            check_sat=True,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
        )
        self.assertTrue(fabs(value(strip_pack.total_length.expr) - 11) <= 1e-2)

    @unittest.skipUnless(license_available, "Problem is too big for unlicensed BARON.")
    @unittest.pytest.mark.expensive
    def test_LBB_constrained_layout(self):
        """Test LBB with constrained layout."""
        exfile = import_file(join(exdir, 'constrained_layout', 'cons_layout_model.py'))
        cons_layout = exfile.build_constrained_layout_model()
        SolverFactory('gdpopt.lbb').solve(
            cons_layout,
            tee=False,
            check_sat=True,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
        )
        objective_value = value(cons_layout.min_dist_cost.expr)
        self.assertTrue(
            fabs(objective_value - 41573) <= 200,
            "Objective value of %s instead of 41573" % objective_value,
        )

    def test_LBB_ex_633_trespalacios(self):
        """Test LBB with Francisco thesis example."""
        exfile = import_file(join(exdir, 'small_lit', 'ex_633_trespalacios.py'))
        model = exfile.build_simple_nonconvex_gdp()
        SolverFactory('gdpopt').solve(
            model,
            algorithm='LBB',
            tee=False,
            check_sat=True,
            minlp_solver=minlp_solver,
            minlp_solver_args=minlp_args,
        )
        objective_value = value(model.obj.expr)
        self.assertAlmostEqual(objective_value, 4.46, 2)


class _FailingSolver:
    """Stand-in solver that fails the way an infrastructure error would."""

    def solve(self, model, **kwds):
        raise RuntimeError("simulated solver infrastructure failure")


class TestGDPoptLBBSubproblemErrors(unittest.TestCase):
    """LBB must not report a solver failure as an infeasible bound."""

    _failing_solver_name = '_gdpopt_lbb_test_failing_solver'

    @classmethod
    def setUpClass(cls):
        SolverFactory.register(
            cls._failing_solver_name, doc='Test solver that always fails'
        )(_FailingSolver)

    @classmethod
    def tearDownClass(cls):
        SolverFactory.unregister(cls._failing_solver_name)

    def _make_solver_model_and_config(self):
        model = ConcreteModel()
        model.x = Var(bounds=(0, 1))
        model.objective = Objective(expr=model.x, sense=minimize)

        solver = GDP_LBB_Solver()
        solver.pyomo_results = SolverResults()
        solver.pyomo_results.problem.sense = minimize
        solver.original_util_block = add_util_block(model)
        add_algebraic_variable_list(solver.original_util_block)

        config = solver.CONFIG()
        config.minlp_solver = self._failing_solver_name
        config.minlp_solver_args = {}
        config.local_minlp_solver = self._failing_solver_name
        config.local_minlp_solver_args = {}
        config.integer_tolerance = 1e-5
        config.time_limit = None
        return solver, model, config

    def test_evaluated_node_solver_error_propagates(self):
        solver, model, config = self._make_solver_model_and_config()
        with self.assertRaisesRegex(
            RuntimeError, "simulated solver infrastructure failure"
        ):
            solver._solve_rnGDP_subproblem(model, config)

    def test_screening_solver_error_propagates(self):
        solver, model, config = self._make_solver_model_and_config()
        with self.assertRaisesRegex(
            RuntimeError, "simulated solver infrastructure failure"
        ):
            solver._solve_local_rnGDP_subproblem(model, config)

    def test_nonlinear_mixed_integer_node_ignores_mip_solver(self):
        model = ConcreteModel()
        model.x = Var(bounds=(0, 2))
        model.y = Var(domain=Binary)
        model.c = Constraint(expr=model.x**2 + model.y >= 0.5)
        model.objective = Objective(expr=model.x + model.y, sense=minimize)

        solver = GDP_LBB_Solver()
        solver.pyomo_results = SolverResults()
        solver.pyomo_results.problem.sense = minimize
        solver.original_util_block = add_util_block(model)
        add_algebraic_variable_list(solver.original_util_block)

        config = solver.CONFIG()
        config.mip_solver = 'glpk'
        config.minlp_solver = self._failing_solver_name
        config.minlp_solver_args = {}
        config.integer_tolerance = 1e-5
        config.time_limit = None

        with self.assertRaisesRegex(
            RuntimeError, "simulated solver infrastructure failure"
        ):
            solver._solve_rnGDP_subproblem(model, config)


if __name__ == '__main__':
    unittest.main()
