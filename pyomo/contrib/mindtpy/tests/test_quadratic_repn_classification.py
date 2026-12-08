# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Tests for QuadraticRepnVisitor-based structural classification in MindtPy."""

from pyomo.common.collections import Bunch
from pyomo.common.tee import capture_output
import pyomo.common.unittest as unittest
import pyomo.environ as pyo
from pyomo.contrib.mindtpy.algorithm_base_class import _MindtPyAlgorithm
from pyomo.contrib.mindtpy.config_options import _get_MindtPy_OA_config
from pyomo.contrib.mindtpy.cut_generation import add_oa_cuts
from pyomo.contrib.mindtpy.util import (
    calc_jacobians,
    create_degree_repn_visitors,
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

        visitors = create_degree_repn_visitors()
        self.assertEqual(get_expression_degree(5, visitors), 0)
        self.assertEqual(get_expression_degree(m.crf, visitors), 0)
        self.assertEqual(get_expression_degree(2 * m.x + 3, visitors), 1)
        self.assertEqual(get_expression_degree(m.x / m.crf, visitors), 1)
        # Expressions containing quadratic subexpressions that cancel
        # algebraically require QuadraticRepnVisitor (linear writers such as
        # the LP writer reject them), so they classify as degree 2.
        self.assertEqual(get_expression_degree((m.x + 1) ** 2 - m.x**2, visitors), 2)
        self.assertEqual(
            get_expression_degree(
                (m.x + m.y) * (m.x - m.y) - m.x**2 + m.y**2, visitors
            ),
            2,
        )
        self.assertEqual(get_expression_degree(m.x * m.z, visitors), 1)
        self.assertEqual(get_expression_degree(m.x / m.z, visitors), 1)
        self.assertEqual(get_expression_degree(m.p_zero * m.x**2 + m.x, visitors), 2)
        self.assertEqual(get_expression_degree(m.x**2 / m.crf, visitors), 2)
        self.assertEqual(get_expression_degree(m.x * m.y * m.z, visitors), 2)
        self.assertIsNone(get_expression_degree(m.x**3, visitors))
        self.assertIsNone(get_expression_degree(pyo.exp(m.x), visitors))
        self.assertIsNone(get_expression_degree(m.x / m.y, visitors))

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

    def test_cloned_model_preserves_constraint_degrees_and_oa_cut_fallback(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10), initialize=2.0)
        m.y = pyo.Var(domain=pyo.Binary, initialize=1)
        m.c_lin = pyo.Constraint(expr=m.x + m.y <= 5)
        m.c_nonlin = pyo.Constraint(expr=m.x**2 <= 2)
        m.obj = pyo.Objective(expr=m.x**2 - 3 * m.y, sense=pyo.minimize)

        algo = _MindtPyAlgorithm()
        algo.config = _get_MindtPy_OA_config()
        algo.set_up_solve_data(m)
        algo.create_utility_block(algo.working_model, 'MindtPy_utils')
        algo.process_objective()

        # Cloned models must retain ComponentMap degree entries keyed by the
        # cloned Constraint objects, including epigraph objective_constr entries.
        cloned = algo.working_model.clone()
        cloned_util = cloned.MindtPy_utils
        self.assertGreater(len(cloned_util.objective_constr), 0)
        for constr in cloned_util.constraint_list:
            self.assertIs(constr.model(), cloned)
            self.assertIn(constr, cloned_util.constraint_degrees)
        self.assertEqual(cloned_util.constraint_degrees[cloned.c_lin], 1)
        self.assertEqual(cloned_util.constraint_degrees[cloned.c_nonlin], 2)

        # Verify add_oa_cuts uncached fallback when constraint_degrees is absent.
        del cloned_util.constraint_degrees
        cloned_util.cuts = pyo.Block()
        cloned_util.cuts.oa_cuts = pyo.ConstraintList()
        cloned_util.cuts.slack_vars = pyo.VarList(domain=pyo.NonNegativeReals)
        jacs = calc_jacobians(
            cloned_util.nonlinear_constraint_list, algo.config.differentiate_mode
        )
        # x=2.0 violates c_nonlin (4 <= 2), so add_oa_cuts must add a cut for
        # c_nonlin (and the nonlinear objective epigraph), skipping c_lin.
        dual_values = [0.0] * len(cloned_util.constraint_list)
        add_oa_cuts(
            cloned,
            dual_values,
            jacs,
            pyo.minimize,
            algo.mip_constraint_polynomial_degree,
            1,
            algo.config,
            Bunch(),
        )
        self.assertGreaterEqual(len(cloned_util.cuts.oa_cuts), 1)
        for cut in cloned_util.cuts.oa_cuts.values():
            # Linear constraint c_lin involves y with coeff 1 and rhs 5; OA cuts
            # should only be generated for nonlinear constraints.
            self.assertEqual(get_expression_degree(cut.body), 1)

    @unittest.skipUnless(
        pyo.SolverFactory('glpk').available(exception_flag=False)
        and pyo.SolverFactory('ipopt').available(exception_flag=False),
        'GLPK and Ipopt solvers are required',
    )
    def test_zero_coeff_nonlinear_objective_with_default_partitioning(self):
        for name, make_obj, expected_tc in [
            ('zero_quad', lambda m: m.p_zero * m.x**2 + m.x - 5 * m.y, tc.optimal),
            (
                'zero_sin',
                lambda m: m.p_zero * pyo.sin(m.x) + m.x - 5 * m.y,
                tc.feasible,
            ),
        ]:
            for regularization in (None, 'level_L1'):
                with self.subTest(case=name, add_regularization=regularization):
                    m = pyo.ConcreteModel()
                    m.x = pyo.Var(bounds=(0, 10), initialize=2.0)
                    m.y = pyo.Var(domain=pyo.Binary, initialize=1)
                    m.p_zero = pyo.Param(initialize=0.0, mutable=True)
                    m.c_nonlin = pyo.Constraint(expr=(m.x - 2) ** 2 <= 1 + m.y)
                    m.obj = pyo.Objective(expr=make_obj(m), sense=pyo.minimize)

                    kwargs = dict(
                        strategy='OA',
                        mip_solver='glpk',
                        nlp_solver='ipopt',
                        partition_obj_nonlinear_terms=True,
                    )
                    if regularization is not None:
                        kwargs['add_regularization'] = regularization
                        kwargs['regularization_mip_threads'] = 1

                    result = pyo.SolverFactory('mindtpy').solve(m, **kwargs)
                    self.assertEqual(result.solver.termination_condition, expected_tc)
                    self.assertAlmostEqual(pyo.value(m.y), 1.0, places=5)
                    self.assertAlmostEqual(pyo.value(m.x), 2.0 - 2.0**0.5, places=4)
                    self.assertAlmostEqual(
                        pyo.value(m.obj), 2.0 - 2.0**0.5 - 5.0, places=4
                    )
