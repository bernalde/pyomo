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
from pyomo.contrib.gdpopt.create_oa_subproblems import add_util_block
from pyomo.contrib.gdpopt.util import move_nonlinear_objective_to_constraints
from pyomo.gdp import Disjunction
from pyomo.opt import TerminationCondition
from pyomo.repn import generate_standard_repn


@unittest.skipUnless(
    pyo.SolverFactory('highs').available(exception_flag=False), 'HiGHS is not available'
)
class TestGLOAAffineMutableParameterExpressions(unittest.TestCase):
    def _add_mutable_crf(self, m):
        m.rate = pyo.Param(initialize=0.075, mutable=True)
        m.years = pyo.Param(initialize=30, mutable=True)
        m.crf = pyo.Expression(expr=m.rate / (1 - (1 + m.rate) ** (-m.years)))

    def test_gloa_keeps_affine_objective(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        self._add_mutable_crf(m)
        m.choose_x = Disjunction(expr=[[m.x == 1], [m.x == 9]])
        m.obj = pyo.Objective(expr=m.x / m.crf, sense=pyo.maximize)

        self.assertTrue(generate_standard_repn(m.obj.expr).is_linear())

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
        self._add_mutable_crf(m)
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
        self._add_mutable_crf(m)
        m.limit = pyo.Constraint(expr=m.x / m.crf <= 9 / m.crf)
        m.choose_x = Disjunction(expr=[[m.x == 1], [m.x == 10]])
        m.obj = pyo.Objective(expr=m.x, sense=pyo.maximize)

        self.assertTrue(generate_standard_repn(m.limit.body).is_linear())

        result = pyo.SolverFactory('gdpopt.gloa').solve(
            m, init_algorithm='no_init', iterlim=1, mip_solver='highs'
        )

        self.assertEqual(
            result.solver.termination_condition, TerminationCondition.maxIterations
        )
        self.assertAlmostEqual(result.problem.upper_bound, 1)

    def test_gloa_does_not_generate_cuts_for_affine_constraint(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(bounds=(0, 10))
        self._add_mutable_crf(m)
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
