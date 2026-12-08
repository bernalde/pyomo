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
import re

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
    SolverFactory,
    value,
    ConcreteModel,
    Var,
    Objective,
    maximize,
    minimize,
)
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import SolverResults, TerminationCondition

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

        with time_code(solver.timing, 'total', is_main_timer=True):
            for relaxed_solver in (None, 'gams'):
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


class TestGDPoptLBBTrivialConstraints(unittest.TestCase):
    """LBB must deactivate trivial constraints (such as fixed XOR equalities)."""

    @unittest.skipUnless(
        SolverFactory('glpk').available(exception_flag=False)
        and SolverFactory('ipopt').available(exception_flag=False),
        "GLPK and Ipopt are required",
    )
    def test_leaf_deactivates_fixed_xor_constraints_with_more_disjunctions_than_vars(
        self,
    ):
        for solve_local in (False, True):
            with self.subTest(solve_local_rnGDP=solve_local):
                m = ConcreteModel()
                m.x = Var(bounds=(0, 10), initialize=5.0)
                m.d1 = Disjunct()
                m.d2 = Disjunct()
                m.d1.c = Constraint(expr=m.x >= 2)
                m.d2.c = Constraint(expr=m.x >= 3)
                m.disj1 = Disjunction(expr=[m.d1, m.d2])
                m.d3 = Disjunct()
                m.d4 = Disjunct()
                m.d3.c = Constraint(expr=(m.x - 4.5) ** 2 <= 1)
                m.d4.c = Constraint(expr=m.x >= 6)
                m.disj2 = Disjunction(expr=[m.d3, m.d4])
                m.obj = Objective(expr=m.x)

                with capture_output() as output:
                    res = SolverFactory('gdpopt.lbb').solve(
                        m,
                        minlp_solver='glpk',
                        local_minlp_solver='glpk',
                        relaxed_nlp_solver='ipopt',
                        relaxed_nlp_solver_args={'tee': True},
                        solve_local_rnGDP=solve_local,
                    )

                self.assertEqual(
                    res.solver.termination_condition, TerminationCondition.optimal
                )
                self.assertAlmostEqual(value(m.x), 3.5, places=4)
                self.assertTrue(value(m.d1.indicator_var))
                self.assertTrue(value(m.d3.indicator_var))
                text = output.getvalue()
                eq_counts = re.findall(
                    r'Total number of equality constraints\.*:\s+(\d+)\b', text
                )
                self.assertTrue(eq_counts)
                self.assertTrue(all(cnt == '0' for cnt in eq_counts), eq_counts)
                self.assertNotIn('too few degrees of freedom', text.lower())

    @unittest.skipUnless(
        SolverFactory('glpk').available(exception_flag=False)
        and SolverFactory('ipopt').available(exception_flag=False),
        "GLPK and Ipopt are required",
    )
    def test_single_variable_single_disjunction_leaf_has_no_spurious_xor_equality(self):
        # On Ipopt 3.13, leaving the fixed XOR equality (1 + 0 == 1) active on
        # a 1-variable leaf makes the subproblem appear square (n_vars == n_eq)
        # and exit at the bound-pushed initial point (4.015) without optimizing.
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10), initialize=5.0)
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d1.c_lin = Constraint(expr=m.x >= 4)
        m.d1.c_nl = Constraint(expr=(m.x - 4.5) ** 2 <= 1)
        m.d2.c_lin = Constraint(expr=m.x >= 5)
        m.d2.c_nl = Constraint(expr=(m.x - 6) ** 2 <= 1)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x)

        with capture_output() as output:
            res = SolverFactory('gdpopt.lbb').solve(
                m,
                minlp_solver='glpk',
                relaxed_nlp_solver='ipopt',
                relaxed_nlp_solver_args={'tee': True},
            )

        self.assertEqual(res.solver.termination_condition, TerminationCondition.optimal)
        self.assertAlmostEqual(value(m.x), 4.0, places=4)
        self.assertTrue(value(m.d1.indicator_var))
        self.assertRegex(
            output.getvalue(), r'Total number of equality constraints\.*:\s+0\b'
        )

    def test_infeasible_trivial_zero_tolerance_and_internal_node_preservation(self):
        from pyomo.opt import SolverStatus

        stub_name = '_gdpopt_lbb_test_trivial_inspector'
        recorded = []

        class _InspectingStubSolver:
            def available(self, exception_flag=True):
                return True

            def solve(self, model, **kwds):
                active_names = [
                    c.local_name
                    for c in model.component_data_objects(
                        Constraint, active=True, descend_into=True
                    )
                ]
                recorded.append(active_names)
                model.x.set_value(2.0)
                res = SolverResults()
                res.solver.status = SolverStatus.ok
                res.solver.termination_condition = TerminationCondition.optimal
                res.problem.lower_bound = 2.0
                res.problem.upper_bound = 2.0
                return res

        def _setup_solver(model, constraint_tolerance=1e-6):
            solver = GDP_LBB_Solver()
            solver.pyomo_results = SolverResults()
            solver.pyomo_results.problem.sense = minimize
            solver.original_util_block = add_util_block(model)
            add_algebraic_variable_list(solver.original_util_block)
            config = solver.CONFIG()
            config.minlp_solver = stub_name
            config.local_minlp_solver = stub_name
            config.relaxed_nlp_solver = stub_name
            config.constraint_tolerance = constraint_tolerance
            config.time_limit = None
            return solver, config

        SolverFactory.register(stub_name)(_InspectingStubSolver)
        try:
            # 1. Violated trivial constraint (x - x >= 1 on [0, 100], missed
            #    by FBBT's default 10 iterations) must be caught before
            #    invoking the subsolver.
            m_inf = ConcreteModel()
            m_inf.x = Var(bounds=(0, 100), initialize=1.0)
            m_inf.c_bad = Constraint(expr=m_inf.x - m_inf.x >= 1)
            m_inf.obj = Objective(expr=m_inf.x)
            solver, cfg = _setup_solver(m_inf)
            self.assertEqual(
                solver._solve_rnGDP_subproblem(m_inf, cfg), (float('inf'), float('inf'))
            )
            self.assertEqual(
                solver._solve_local_rnGDP_subproblem(m_inf, cfg),
                (float('-inf'), float('inf')),
            )
            self.assertEqual(len(recorded), 0)

            # 2. Internal node with one branched disjunction (fixed XOR) and
            #    one unbranched disjunction (unfixed XOR) under tolerance=0.0:
            #    fixed XOR is deactivated without false infeasibility while
            #    unbranched XOR stays active.
            m_mix = ConcreteModel()
            m_mix.x = Var(bounds=(0, 10), initialize=1.0)
            m_mix.d1 = Disjunct()
            m_mix.d2 = Disjunct()
            m_mix.d1.c = Constraint(expr=m_mix.x >= 2)
            m_mix.d2.c = Constraint(expr=m_mix.x >= 3)
            m_mix.disj1 = Disjunction(expr=[m_mix.d1, m_mix.d2])
            m_mix.d3 = Disjunct()
            m_mix.d4 = Disjunct()
            m_mix.d3.c = Constraint(expr=m_mix.x >= 1)
            m_mix.d4.c = Constraint(expr=m_mix.x >= 4)
            m_mix.disj2 = Disjunction(expr=[m_mix.d3, m_mix.d4])
            m_mix.obj = Objective(expr=m_mix.x)

            m_mix.d1.indicator_var.fix(True)
            m_mix.d2.deactivate()
            solver, cfg = _setup_solver(m_mix, constraint_tolerance=0.0)
            lb, ub = solver._solve_rnGDP_subproblem(m_mix, cfg)
            self.assertAlmostEqual(lb, 2.0)
            self.assertAlmostEqual(ub, 2.0)
            self.assertEqual(len(recorded), 1)
            self.assertNotIn('disj1_xor', recorded[0])
            self.assertIn('disj2_xor', recorded[0])

            # Same check for local screening path
            lb_loc, ub_loc = solver._solve_local_rnGDP_subproblem(m_mix, cfg)
            self.assertEqual(lb_loc, float('-inf'))
            self.assertAlmostEqual(ub_loc, 2.0)
            self.assertEqual(len(recorded), 2)
            self.assertNotIn('disj1_xor', recorded[1])
            self.assertIn('disj2_xor', recorded[1])
        finally:
            SolverFactory.unregister(stub_name)


if __name__ == '__main__':
    unittest.main()
