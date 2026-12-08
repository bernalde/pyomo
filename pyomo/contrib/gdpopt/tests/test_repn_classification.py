# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Tests for LinearRepnVisitor-based classification and caching in GDPopt."""

import logging

import pyomo.common.unittest as unittest
import pyomo.environ as pyo
from pyomo.common.collections import Bunch
from pyomo.common.tee import capture_output
from pyomo.contrib.gdpopt.create_oa_subproblems import (
    add_algebraic_variable_list,
    add_boolean_variable_lists,
    add_constraint_list,
    add_disjunct_list,
    add_util_block,
    initialize_discrete_problem,
)
from pyomo.contrib.gdpopt.loa import GDP_LOA_Solver
from pyomo.contrib.gdpopt.solve_subproblem import call_appropriate_subproblem_solver
from pyomo.contrib.gdpopt.util import (
    create_linear_repn_visitor,
    is_constraint_linear,
    is_linear_expression,
    move_nonlinear_objective_to_constraints,
    time_code,
)
from pyomo.contrib.mcpp.pyomo_mcpp import mcpp_available
from pyomo.core.expr import Expr_if
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import TerminationCondition as tc


def _add_mutable_crf(model):
    model.rate = pyo.Param(initialize=0.075, mutable=True)
    model.years = pyo.Param(initialize=30, mutable=True)
    model.crf = pyo.Expression(
        expr=model.rate / (1 - (1 + model.rate) ** (-model.years))
    )


class TestGDPoptRepnClassification(unittest.TestCase):
    def test_is_linear_expression_edge_cases(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        m.y = pyo.Var(bounds=(0, 10))
        m.z = pyo.Var(bounds=(0, 10))
        m.z.fix(2.0)
        m.z0 = pyo.Var(bounds=(0, 10))
        m.z0.fix(0.0)
        m.p0 = pyo.Param(initialize=0.0, mutable=True)
        _add_mutable_crf(m)

        visitor = create_linear_repn_visitor()
        self.assertTrue(is_linear_expression(5, visitor=visitor))
        self.assertTrue(is_linear_expression(m.crf, visitor=visitor))
        self.assertTrue(is_linear_expression(2 * m.x + 3, visitor=visitor))
        self.assertTrue(is_linear_expression(m.x / m.crf, visitor=visitor))
        self.assertTrue(is_linear_expression(m.x * m.z, visitor=visitor))
        self.assertTrue(is_linear_expression(m.x / m.z, visitor=visitor))
        # Expr_if with fixed condition simplifies cleanly to a linear branch
        self.assertTrue(
            is_linear_expression(
                Expr_if(IF=m.z >= 1, THEN=2 * m.x + 1, ELSE=3 * m.x), visitor=visitor
            )
        )
        # Expr_if with unfixed condition is nonlinear
        self.assertFalse(
            is_linear_expression(
                Expr_if(IF=m.x >= 1, THEN=2 * m.y, ELSE=3 * m.y), visitor=visitor
            )
        )
        # Cancelled or zero-multiplied nonlinear terms are rejected by linear
        # writers (such as the LP writer) and must classify as non-linear.
        self.assertFalse(is_linear_expression((m.x + 1) ** 2 - m.x**2, visitor=visitor))
        self.assertFalse(is_linear_expression(m.p0 * m.x**2 + m.x, visitor=visitor))
        self.assertFalse(is_linear_expression(0 * m.x**2 + m.x, visitor=visitor))
        self.assertFalse(is_linear_expression(m.z0 * m.x**2 + m.x, visitor=visitor))
        self.assertFalse(is_linear_expression(m.x**2 / m.crf, visitor=visitor))
        self.assertFalse(is_linear_expression(pyo.exp(m.x), visitor=visitor))
        # InvalidNumber expressions must return False without raising
        self.assertFalse(is_linear_expression(m.x / m.z0, visitor=visitor))
        self.assertFalse(is_linear_expression(pyo.log(m.z0) + m.x, visitor=visitor))

    def test_move_nonlinear_objective_handles_mutable_param_affine(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.obj = pyo.Objective(expr=m.x / m.crf + 1)
        util = add_util_block(m)
        add_algebraic_variable_list(util)

        self.assertIsNone(
            move_nonlinear_objective_to_constraints(util, logging.getLogger(__name__))
        )
        self.assertTrue(m.obj.active)

        # Nonlinear objective is moved and marked False in constraint_is_linear
        m2 = pyo.ConcreteModel()
        m2.x = pyo.Var(bounds=(0, 10))
        m2.obj = pyo.Objective(expr=m2.x**2)
        util2 = add_util_block(m2)
        add_algebraic_variable_list(util2)
        util2.constraint_is_linear = pyo.ComponentMap()
        moved = move_nonlinear_objective_to_constraints(
            util2, logging.getLogger(__name__)
        )
        self.assertIs(moved, m2.obj)
        self.assertFalse(m2.obj.active)
        self.assertFalse(util2.constraint_is_linear[util2.objective_constr])

    def test_initialize_discrete_problem_caches_and_clones_constraint_linearity(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10), initialize=2.0)
        m.p0 = pyo.Param(initialize=0.0, mutable=True)
        _add_mutable_crf(m)
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d1.c_lin = pyo.Constraint(expr=m.x >= 1)
        m.d1.c_affine_param = pyo.Constraint(expr=m.x / m.crf >= 2 / m.crf)
        m.d1.c_zero_quad = pyo.Constraint(expr=m.p0 * m.x**2 + m.x >= 1.5)
        m.d2.c_cancelled = pyo.Constraint(expr=(m.x + 1) ** 2 - m.x**2 >= 3)
        m.d2.c_nonlin = pyo.Constraint(expr=m.x**2 <= 25)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = pyo.Objective(expr=m.x / m.crf)

        util = add_util_block(m)
        add_disjunct_list(util)
        add_algebraic_variable_list(util)
        add_boolean_variable_lists(util)
        add_constraint_list(util)

        solver = GDP_LOA_Solver()
        config = solver.CONFIG()
        config.init_algorithm = 'no_init'
        discrete_util = initialize_discrete_problem(util, None, config, solver)
        discrete = discrete_util.parent_block()

        # Verify cache keys exist on both original and cloned discrete models
        self.assertTrue(util.constraint_is_linear[m.d1.c_lin])
        self.assertTrue(util.constraint_is_linear[m.d1.c_affine_param])
        self.assertFalse(util.constraint_is_linear[m.d1.c_zero_quad])
        self.assertFalse(util.constraint_is_linear[m.d2.c_cancelled])
        self.assertFalse(util.constraint_is_linear[m.d2.c_nonlin])

        for c in (
            discrete.d1.c_lin,
            discrete.d1.c_affine_param,
            discrete.d1.c_zero_quad,
            discrete.d2.c_cancelled,
            discrete.d2.c_nonlin,
        ):
            self.assertIn(c, discrete_util.constraint_is_linear)
            self.assertIs(c.model(), discrete)

        # Verify BigM transformed linear and mutable-param affine disjunct
        # constraints, while skipping zero-coeff, cancelled, and nonlinear ones.
        bigm = pyo.TransformationFactory('gdp.bigm')
        self.assertGreater(len(bigm.get_transformed_constraints(discrete.d1.c_lin)), 0)
        self.assertGreater(
            len(bigm.get_transformed_constraints(discrete.d1.c_affine_param)), 0
        )
        for skipped_c in (
            discrete.d1.c_zero_quad,
            discrete.d2.c_cancelled,
            discrete.d2.c_nonlin,
        ):
            with self.assertRaises(Exception):
                bigm.get_transformed_constraints(skipped_c)

        # Verify helper works with and without cache
        self.assertTrue(is_constraint_linear(discrete.d1.c_affine_param, discrete_util))
        self.assertFalse(is_constraint_linear(discrete.d1.c_zero_quad, None))

    @unittest.skipUnless(
        pyo.SolverFactory('glpk').available(exception_flag=False),
        'GLPK solver is not available',
    )
    def test_continuous_mutable_param_affine_solves_as_lp(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.c = pyo.Constraint(expr=m.x / m.crf >= 2 / m.crf)
        m.obj = pyo.Objective(expr=m.x / m.crf)

        # Sentinel nlp_solver proves solve_continuous_problem routes to LP solver
        result = pyo.SolverFactory('gdpopt.loa').solve(
            m, mip_solver='glpk', nlp_solver='sentinel_unavailable_nlp'
        )
        self.assertAlmostEqual(pyo.value(m.x), 2.0, places=5)
        self.assertAlmostEqual(
            result.problem.upper_bound, 2.0 / pyo.value(m.crf), places=5
        )

    @unittest.skipUnless(
        pyo.SolverFactory('glpk').available(exception_flag=False)
        and pyo.SolverFactory('ipopt').available(exception_flag=False),
        'GLPK and Ipopt solvers are required',
    )
    def test_loa_handles_mutable_param_affine_and_zero_coeff_nonlinear(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10), initialize=2.0)
        m.p0 = pyo.Param(initialize=0.0, mutable=True)
        _add_mutable_crf(m)
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d1.c_affine = pyo.Constraint(expr=m.x / m.crf >= 3 / m.crf)
        m.d1.c_zero_quad = pyo.Constraint(expr=m.p0 * m.x**2 + m.x >= 4)
        m.d2.c_cancelled = pyo.Constraint(expr=(m.x + 1) ** 2 - m.x**2 >= 5)
        m.d2.c_nonlin = pyo.Constraint(expr=(m.x - 2) ** 2 <= 1)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = pyo.Objective(expr=m.x / m.crf)

        result = pyo.SolverFactory('gdpopt.loa').solve(
            m, mip_solver='glpk', nlp_solver='ipopt', init_algorithm='set_covering'
        )
        self.assertIn(result.solver.termination_condition, {tc.optimal, tc.feasible})
        self.assertAlmostEqual(pyo.value(m.x), 2.0, places=4)
        self.assertTrue(pyo.value(m.d2.indicator_var))

    @unittest.skipUnless(
        mcpp_available()
        and pyo.SolverFactory('glpk').available(exception_flag=False)
        and pyo.SolverFactory('ipopt').available(exception_flag=False),
        'MC++, GLPK, and Ipopt are required',
    )
    def test_gloa_skips_mutable_param_affine_constraints(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10), initialize=2.0)
        _add_mutable_crf(m)
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d1.c_affine = pyo.Constraint(expr=m.x / m.crf >= 4 / m.crf)
        m.d2.c_nonlin = pyo.Constraint(expr=(m.x - 3) ** 2 <= 1)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = pyo.Objective(expr=m.x / m.crf)

        result = pyo.SolverFactory('gdpopt.gloa').solve(
            m, mip_solver='glpk', nlp_solver='ipopt', init_algorithm='set_covering'
        )
        self.assertEqual(result.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(pyo.value(m.x), 2.0, places=4)
        self.assertTrue(pyo.value(m.d2.indicator_var))

    @unittest.skipUnless(
        pyo.SolverFactory('glpk').available(exception_flag=False)
        and pyo.SolverFactory('ipopt').available(exception_flag=False),
        'GLPK and Ipopt solvers are required',
    )
    def test_enumerate_dispatches_nonlinear_objective_with_linear_constraints(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10), initialize=1.0)
        m.d1 = Disjunct()
        m.d2 = Disjunct()
        m.d1.c = pyo.Constraint(expr=m.x >= 2)
        m.d2.c = pyo.Constraint(expr=m.x >= 5)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = pyo.Objective(expr=(m.x - 3) ** 2)

        result = pyo.SolverFactory('gdpopt.enumerate').solve(
            m, mip_solver='glpk', nlp_solver='ipopt'
        )
        self.assertEqual(result.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(pyo.value(m.x), 3.0, places=5)
        self.assertAlmostEqual(pyo.value(m.obj), 0.0, places=5)
        self.assertTrue(pyo.value(m.d1.indicator_var))

    @unittest.skipUnless(
        pyo.SolverFactory('glpk').available(exception_flag=False),
        'GLPK solver is not available',
    )
    def test_call_appropriate_subproblem_solver_detects_fixed_bilinear_as_linear(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        m.y = pyo.Var(domain=pyo.Binary)
        m.c = pyo.Constraint(expr=m.y * m.x >= 4)
        m.obj = pyo.Objective(expr=m.x)

        util = add_util_block(m)
        # Before fixing y, m.c is nonlinear; after fixing y=1, subproblem is linear
        self.assertFalse(is_linear_expression(m.c.body))
        m.y.fix(1)

        solver = GDP_LOA_Solver()
        solver.timing = Bunch()
        config = solver.CONFIG()
        config.mip_solver = 'glpk'
        config.mip_solver_args = dict(tee=True)
        config.nlp_solver = 'sentinel_unavailable_nlp'

        with time_code(solver.timing, 'total', is_main_timer=True):
            with capture_output() as output:
                term = call_appropriate_subproblem_solver(util, solver, config)

        self.assertIs(term, tc.optimal)
        self.assertIn('GLPSOL--GLPK LP/MIP Solver', output.getvalue())
        self.assertAlmostEqual(pyo.value(m.x), 4.0, places=5)
