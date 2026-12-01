# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Tests for QuadraticRepnVisitor-based structural classification in MindtPy."""

from pyomo.common.tee import capture_output
import pyomo.common.unittest as unittest
import pyomo.environ as pyo
from pyomo.contrib.mindtpy.algorithm_base_class import _MindtPyAlgorithm
from pyomo.contrib.mindtpy.config_options import _get_MindtPy_OA_config
from pyomo.contrib.mindtpy.util import (
    create_quadratic_repn_visitor,
    get_expression_degree,
)
from pyomo.opt import TerminationCondition as tc


def _add_mutable_crf(model):
    model.rate = pyo.Param(initialize=0.075, mutable=True)
    model.years = pyo.Param(initialize=30, mutable=True)
    model.crf = pyo.Expression(
        expr=model.rate / (1 - (1 + model.rate) ** (-model.years))
    )


class TestMindtPyQuadraticRepnClassification(unittest.TestCase):
    def test_get_expression_degree_edge_cases(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        m.y = pyo.Var(bounds=(0, 10))
        m.z = pyo.Var(bounds=(0, 10))
        m.z.fix(2.0)
        m.p_zero = pyo.Param(initialize=0.0, mutable=True)
        _add_mutable_crf(m)

        visitor = create_quadratic_repn_visitor()
        self.assertEqual(get_expression_degree(5, visitor), 0)
        self.assertEqual(get_expression_degree(m.crf, visitor), 0)
        self.assertEqual(get_expression_degree(2 * m.x + 3, visitor), 1)
        self.assertEqual(get_expression_degree(m.x / m.crf, visitor), 1)
        # Expressions containing quadratic subexpressions that cancel
        # algebraically require QuadraticRepnVisitor (linear writers such as
        # the LP writer reject them), so they classify as degree 2.
        self.assertEqual(get_expression_degree((m.x + 1) ** 2 - m.x**2, visitor), 2)
        self.assertEqual(
            get_expression_degree((m.x + m.y) * (m.x - m.y) - m.x**2 + m.y**2, visitor),
            2,
        )
        self.assertEqual(get_expression_degree(m.x * m.z, visitor), 1)
        self.assertEqual(get_expression_degree(m.x / m.z, visitor), 1)
        self.assertEqual(get_expression_degree(m.p_zero * m.x**2 + m.x, visitor), 2)
        self.assertEqual(get_expression_degree(m.x**2 / m.crf, visitor), 2)
        self.assertEqual(get_expression_degree(m.x * m.y * m.z, visitor), 2)
        self.assertIsNone(get_expression_degree(m.x**3, visitor))
        self.assertIsNone(get_expression_degree(pyo.exp(m.x), visitor))
        self.assertIsNone(get_expression_degree(m.x / m.y, visitor))

    def test_create_utility_block_caches_degrees_and_classifies_structures(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        m.y = pyo.Var(domain=pyo.Binary)
        _add_mutable_crf(m)
        m.c_affine_param = pyo.Constraint(expr=m.x / m.crf <= 5)
        m.c_cancelled_quad = pyo.Constraint(expr=(m.x + 1) ** 2 - m.x**2 <= 10)
        m.c_quad_param = pyo.Constraint(expr=(m.x**2) / m.crf <= 20)
        m.c_cubic = pyo.Constraint(expr=m.x**3 + m.y <= 50)
        m.obj = pyo.Objective(expr=m.x / m.crf + m.y)

        for quad_strategy, expected_lin, expected_nonlin in [
            (0, 1, 3),
            (1, 1, 3),
            (2, 3, 1),
        ]:
            with self.subTest(quadratic_strategy=quad_strategy):
                algo = _MindtPyAlgorithm()
                algo.config = _get_MindtPy_OA_config()
                algo.config.quadratic_strategy = quad_strategy
                algo.set_up_solve_data(m)
                algo.create_utility_block(algo.working_model, 'MindtPy_utils')
                util = algo.working_model.MindtPy_utils

                self.assertEqual(util.objective_polynomial_degree, 1)
                self.assertEqual(len(util.linear_constraint_list), expected_lin)
                self.assertEqual(len(util.nonlinear_constraint_list), expected_nonlin)
                self.assertTrue(util.has_quadratic_constraints)
                self.assertTrue(util.has_nonquadratic_constraints)
                self.assertEqual(
                    util.constraint_degrees[algo.working_model.c_affine_param], 1
                )
                self.assertEqual(
                    util.constraint_degrees[algo.working_model.c_cancelled_quad], 2
                )
                self.assertEqual(
                    util.constraint_degrees[algo.working_model.c_quad_param], 2
                )
                self.assertIsNone(util.constraint_degrees[algo.working_model.c_cubic])

    def test_constant_mutable_param_objective_disables_dual_bound(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.c = pyo.Constraint(expr=m.x >= 1)
        m.obj = pyo.Objective(expr=m.crf)

        algo = _MindtPyAlgorithm()
        algo.config = _get_MindtPy_OA_config()
        algo.config.use_dual_bound = True
        algo.set_up_solve_data(m)
        self.assertFalse(algo.config.use_dual_bound)

    @unittest.skipUnless(
        pyo.SolverFactory('glpk').available(exception_flag=False)
        and pyo.SolverFactory('ipopt').available(exception_flag=False),
        'GLPK and Ipopt solvers are required',
    )
    def test_continuous_mutable_param_affine_short_circuits_as_lp(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        _add_mutable_crf(m)
        m.c = pyo.Constraint(expr=m.x / m.crf >= 2 / m.crf)
        m.obj = pyo.Objective(expr=m.x / m.crf, sense=pyo.minimize)

        with capture_output() as output:
            result = pyo.SolverFactory('mindtpy').solve(
                m, strategy='OA', mip_solver='glpk', nlp_solver='ipopt', tee=True
            )
        self.assertIn(
            'Your model is an LP (linear program). Using MIP solver glpk to solve.',
            output.getvalue(),
        )
        self.assertEqual(result.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(pyo.value(m.x), 2.0, places=5)
        self.assertAlmostEqual(pyo.value(m.obj), 2.0 / pyo.value(m.crf), places=5)

    @unittest.skipUnless(
        pyo.SolverFactory('glpk').available(exception_flag=False)
        and pyo.SolverFactory('ipopt').available(exception_flag=False),
        'GLPK and Ipopt solvers are required',
    )
    def test_mindtpy_oa_solves_minlp_with_mutable_param_affine_and_cancelled_quad(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10), initialize=2.0)
        m.y = pyo.Var(domain=pyo.Binary, initialize=1)
        _add_mutable_crf(m)

        # Affine in x with nonlinear mutable-parameter coefficient (stays in LP master)
        m.c_affine = pyo.Constraint(expr=m.x / m.crf <= (4.0 + 2.0 * m.y) / m.crf)
        # Cancelled-quadratic constraint (degree 2; handled cleanly by OA cuts under LP master)
        m.c_cancelled = pyo.Constraint(expr=(m.x + 1) ** 2 - m.x**2 >= 3)
        # Genuine convex quadratic constraint (nonlinear under quadratic_strategy=0)
        m.c_nonlin = pyo.Constraint(expr=(m.x - 3) ** 2 <= 4 * m.y + 0.25)
        m.obj = pyo.Objective(expr=m.x / m.crf - 10 * m.y, sense=pyo.minimize)

        result = pyo.SolverFactory('mindtpy').solve(
            m, strategy='OA', mip_solver='glpk', nlp_solver='ipopt'
        )
        self.assertEqual(result.solver.termination_condition, tc.optimal)
        self.assertAlmostEqual(pyo.value(m.y), 1.0, places=5)
        self.assertAlmostEqual(pyo.value(m.x), 1.0, places=5)
        self.assertAlmostEqual(
            pyo.value(m.obj), 1.0 / pyo.value(m.crf) - 10.0, places=4
        )
