# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import logging
from unittest.mock import patch

import pyomo.environ as pyo
from pyomo.common import unittest
from pyomo.contrib.gdpopt.branch_and_bound import GDP_LBB_Solver
from pyomo.contrib.gdpopt.create_oa_subproblems import add_util_block
from pyomo.contrib.gdpopt.util import is_affine, move_nonlinear_objective_to_constraints
from pyomo.gdp import Disjunction
from pyomo.opt import TerminationCondition
from pyomo.repn import generate_standard_repn


class _StopAfterLBBPreprocessing(Exception):
    pass


def _add_mutable_crf(m):
    """Add the dimensionless mutable-parameter coefficient from issue #4036."""
    m.rate = pyo.Param(initialize=0.075, mutable=True)
    m.years = pyo.Param(initialize=30, mutable=True)
    m.crf = pyo.Expression(expr=m.rate / (1 - (1 + m.rate) ** (-m.years)))


@unittest.skipUnless(
    pyo.SolverFactory('highs').available(exception_flag=False), 'HiGHS is not available'
)
class TestGLOAAffineMutableParameterExpressions(unittest.TestCase):
    def test_gloa_keeps_affine_objective(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.choose_x = Disjunction(expr=[[m.x == 1], [m.x == 9]])
        m.obj = pyo.Objective(expr=m.x / m.crf, sense=pyo.maximize)

        self.assertIsNone(m.obj.expr.polynomial_degree())
        self.assertTrue(generate_standard_repn(m.obj.expr).is_linear())
        self.assertTrue(is_affine(m.obj.expr))

        result = pyo.SolverFactory('gdpopt.gloa').solve(
            m, init_algorithm='no_init', iterlim=1, mip_solver='highs'
        )

        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.maxIterations
        )
        self.assertAlmostEqual(result.problem.upper_bound, 9 / pyo.value(m.crf))

    def test_gloa_does_not_replace_affine_objective(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.obj = pyo.Objective(expr=m.x / m.crf, sense=pyo.maximize)
        util_block = add_util_block(m)
        util_block.algebraic_variable_list = []

        original_obj = move_nonlinear_objective_to_constraints(
            util_block, logging.getLogger(__name__)
        )

        self.assertIsNone(original_obj)
        self.assertTrue(m.obj.active)
        self.assertFalse(hasattr(util_block, 'objective_value'))

    def test_gloa_keeps_affine_constraint(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.limit = pyo.Constraint(expr=m.x / m.crf <= 9 / m.crf)
        m.choose_x = Disjunction(expr=[[m.x == 1], [m.x == 10]])
        m.obj = pyo.Objective(expr=m.x, sense=pyo.maximize)

        self.assertIsNone(m.limit.body.polynomial_degree())
        self.assertTrue(generate_standard_repn(m.limit.body).is_linear())
        self.assertTrue(is_affine(m.limit.body))

        result = pyo.SolverFactory('gdpopt.gloa').solve(
            m, init_algorithm='no_init', iterlim=1, mip_solver='highs'
        )

        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.maxIterations
        )
        self.assertAlmostEqual(result.problem.upper_bound, 1)

    def test_continuous_affine_model_uses_mip_solver(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.limit = pyo.Constraint(expr=m.x / m.crf <= 9 / m.crf)
        m.obj = pyo.Objective(expr=m.x / m.crf, sense=pyo.maximize)

        result = pyo.SolverFactory('gdpopt.gloa').solve(
            m, mip_solver='highs', nlp_solver='not_available'
        )

        self.assertAlmostEqual(result.problem.lower_bound, 9 / pyo.value(m.crf))
        self.assertAlmostEqual(result.problem.upper_bound, 9 / pyo.value(m.crf))
        self.assertAlmostEqual(pyo.value(m.x), 9)

    def test_affine_subproblem_uses_mip_solver(self):
        """Keep an unfixed CRF-coefficient constraint on the LP subproblem."""
        m = pyo.ConcreteModel()
        m.selector = pyo.Var(bounds=(0, 1))
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.limit = pyo.Constraint(expr=m.x / m.crf <= 1 / m.crf)
        m.choose_selector = Disjunction(expr=[[m.selector == 0], [m.selector == 1]])
        m.obj = pyo.Objective(expr=m.x, sense=pyo.maximize)

        def check_subproblem(solver, subproblem, util_block):
            self.assertTrue(subproblem.limit.active)
            self.assertFalse(subproblem.x.fixed)
            self.assertIsNone(subproblem.limit.body.polynomial_degree())
            self.assertTrue(is_affine(subproblem.limit.body))

        result = pyo.SolverFactory('gdpopt.gloa').solve(
            m,
            init_algorithm='no_init',
            mip_solver='highs',
            nlp_solver='not_available',
            subproblem_presolve=False,
            call_before_subproblem_solve=check_subproblem,
        )

        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.optimal
        )
        self.assertAlmostEqual(result.problem.lower_bound, 1)
        self.assertAlmostEqual(result.problem.upper_bound, 1)
        self.assertAlmostEqual(pyo.value(m.x), 1)

    def test_set_covering_skips_affine_disjuncts(self):
        """Do not initialize disjuncts whose constraints are all affine."""
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.choose_x = Disjunction(
            expr=[[m.x / m.crf <= 1 / m.crf], [m.x / m.crf >= 2 / m.crf]]
        )
        m.obj = pyo.Objective(expr=m.x)
        solver = pyo.SolverFactory('gdpopt.gloa')

        result = solver.solve(
            m,
            init_algorithm='set_covering',
            set_cover_iterlim=1,
            mip_solver='highs',
            nlp_solver='not_available',
        )

        self.assertEqual(solver.initialization_iteration, 0)
        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.optimal
        )
        self.assertAlmostEqual(pyo.value(m.x), 0)

    def test_gloa_does_not_generate_cuts_for_affine_constraint(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.limit = pyo.Constraint(expr=m.x / m.crf <= 9 / m.crf)
        m.choose_x = Disjunction(expr=[[m.x == 1], [m.x == 10]])
        m.obj = pyo.Objective(expr=m.x, sense=pyo.maximize)

        with patch(
            'pyomo.contrib.gdpopt.gloa.mc',
            side_effect=AssertionError('affine constraint sent to MC++'),
        ):
            result = pyo.SolverFactory('gdpopt.gloa').solve(
                m, init_algorithm='no_init', mip_solver='highs', nlp_solver='highs'
            )

        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.optimal
        )
        self.assertAlmostEqual(result.problem.upper_bound, 1)


class TestLBBAffineMutableParameterExpressions(unittest.TestCase):
    def test_lbb_keeps_affine_constraints_in_root_relaxation(self):
        """Inspect LBB preprocessing without requiring an optional MINLP solver."""
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.choose_x = Disjunction(
            expr=[[m.x / m.crf <= 1 / m.crf], [m.x / m.crf >= 2 / m.crf]]
        )
        m.obj = pyo.Objective(expr=m.x)

        def stop_after_preprocessing(solver, node_data, node_model, config):
            util_block = node_model.component(solver.original_util_block.name)
            constraints = [
                constr
                for disjunct in util_block.disjunct_list
                for constr in disjunct.component_data_objects(
                    pyo.Constraint, active=None
                )
            ]
            self.assertEqual(len(constraints), 2)
            self.assertTrue(all(constr.active for constr in constraints))
            self.assertEqual(len(util_block.disjunct_to_nonlinear_constraints), 0)
            raise _StopAfterLBBPreprocessing

        with patch.object(
            GDP_LBB_Solver, '_prescreen_node', new=stop_after_preprocessing
        ):
            with self.assertRaises(_StopAfterLBBPreprocessing):
                pyo.SolverFactory('gdpopt.lbb').solve(m, minlp_solver='not_available')


@unittest.skipUnless(
    pyo.SolverFactory('glpk').available(exception_flag=False), 'GLPK is not available'
)
class TestGLOAAffineExprIf(unittest.TestCase):
    def test_gloa_keeps_affine_expr_if_constraint(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        m.sw = pyo.Var(bounds=(0, 1), initialize=1)
        m.sw.fix(1)
        m.limit = pyo.Constraint(
            expr=pyo.Expr_if(IF=m.sw >= 0.5, THEN=m.x, ELSE=2 * m.x) <= 1
        )
        m.choose_x = Disjunction(expr=[[m.x >= 0], [m.x == 10]])
        m.obj = pyo.Objective(expr=m.x, sense=pyo.maximize)

        self.assertEqual(m.limit.body.polynomial_degree(), 1)
        self.assertFalse(generate_standard_repn(m.limit.body).is_linear())
        self.assertTrue(is_affine(m.limit.body))

        result = pyo.SolverFactory('gdpopt.gloa').solve(
            m, init_algorithm='no_init', iterlim=1, mip_solver='glpk'
        )

        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.maxIterations
        )
        self.assertAlmostEqual(result.problem.upper_bound, 1)
