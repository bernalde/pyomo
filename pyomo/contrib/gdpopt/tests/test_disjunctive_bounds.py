# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

"""Tests for GDPopt's optional disjunctive variable bound computation
(`calc_disjunctive_bounds` / `obbt_disjunctive_bounds`)."""

import pyomo.common.unittest as unittest

from pyomo.contrib.gdp_bounds.info import disjunctive_bounds
from pyomo.contrib.gdpopt.create_oa_subproblems import (
    add_algebraic_variable_list,
    add_boolean_variable_lists,
    add_constraints_by_disjunct,
    add_disjunct_list,
    add_util_block,
    initialize_discrete_problem,
)
from pyomo.contrib.gdpopt.gloa import GDP_GLOA_Solver
from pyomo.contrib.mcpp.pyomo_mcpp import mcpp_available
from pyomo.environ import ConcreteModel, Objective, SolverFactory, Var, value
from pyomo.gdp import Disjunction

mip_solver = 'glpk'
nlp_solver = 'ipopt'


def make_bounds_model():
    """GDP whose linear disjunct constraints imply disjunctive bounds on x:
    [3, 5] in the first disjunct and [-10, -2] in the second. The third
    disjunct is linearly infeasible, so the bounds computation prunes it."""
    m = ConcreteModel()
    m.x = Var(bounds=(-10, 10))
    m.y = Var(bounds=(0, 100))
    m.disjunction = Disjunction(
        expr=[
            [m.x >= 3, m.x <= 5, m.y >= m.x**2],
            [m.x <= -2, m.y >= 1],
            [m.x >= 4, m.x <= 1],
        ]
    )
    m.obj = Objective(expr=m.x + m.y)
    return m


class TestDisjunctiveBoundsWiring(unittest.TestCase):
    """Check that the discrete problem is built with disjunctive variable
    bounds when `calc_disjunctive_bounds` is set."""

    def _initialize_discrete_problem(self, m, **config_args):
        # Mirror the preprocessing the GDPopt algorithms perform before
        # building the discrete problem (see _GDPoptAlgorithm.solve and
        # GDP_GLOA_Solver._solve_gdp).
        util_block = add_util_block(m)
        add_disjunct_list(util_block)
        add_boolean_variable_lists(util_block)
        add_algebraic_variable_list(util_block)
        add_constraints_by_disjunct(util_block)
        config = GDP_GLOA_Solver.CONFIG(dict(init_algorithm='no_init', **config_args))
        # The subproblem and solver arguments are only used by the
        # initialization algorithms, and 'no_init' does nothing.
        return initialize_discrete_problem(util_block, None, config, None)

    def test_fbbt_bounds_computed_on_discrete_problem(self):
        m = make_bounds_model()
        discrete_util = self._initialize_discrete_problem(
            m, calc_disjunctive_bounds=True
        )
        discrete = discrete_util.parent_block()
        disjuncts = discrete.disjunction.disjuncts

        self.assertEqual(disjuncts[0]._disj_var_bounds[discrete.x], (3, 5))
        self.assertEqual(disjuncts[1]._disj_var_bounds[discrete.x], (-10, -2))

    def test_bounds_visible_to_cut_generation(self):
        # GLOA's affine cut generation looks bounds up from the parent block
        # of each untransformed constraint: make sure that exact lookup finds
        # the computed bounds on the transformed discrete problem.
        m = make_bounds_model()
        discrete_util = self._initialize_discrete_problem(
            m, calc_disjunctive_bounds=True
        )
        discrete = discrete_util.parent_block()

        constraints = discrete_util.constraints_by_disjunct[
            discrete.disjunction.disjuncts[0]
        ]
        self.assertGreater(len(constraints), 0)
        bounds = disjunctive_bounds(constraints[0].parent_block())
        self.assertEqual(bounds[discrete.x], (3, 5))

    def test_infeasible_disjunct_pruned(self):
        m = make_bounds_model()
        discrete_util = self._initialize_discrete_problem(
            m, calc_disjunctive_bounds=True
        )
        discrete = discrete_util.parent_block()
        pruned = discrete.disjunction.disjuncts[2]

        # The pruned disjunct was deactivated with its indicator fixed to
        # False, and the GDP-to-MILP transformation succeeded regardless
        # (initialize_discrete_problem runs it after the bounds computation).
        self.assertFalse(pruned.active)
        self.assertTrue(pruned.indicator_var.is_fixed())
        self.assertFalse(value(pruned.indicator_var))

    def test_no_bounds_computed_by_default(self):
        m = make_bounds_model()
        discrete_util = self._initialize_discrete_problem(m)
        discrete = discrete_util.parent_block()

        for disjunct in discrete.disjunction.disjuncts:
            self.assertFalse(hasattr(disjunct, '_disj_var_bounds'))

    @unittest.skipUnless(
        SolverFactory(mip_solver).available(), "MIP solver not available"
    )
    def test_obbt_bounds_computed_on_discrete_problem(self):
        # A model where OBBT is strictly tighter than FBBT: within the first
        # disjunct, max x s.t. x + y <= 4 and x - y <= 2 is 3 (at y = 1),
        # while interval arithmetic (FBBT) can only conclude x <= 4. This
        # pins the obbt_disjunctive_bounds flag to the OBBT code path.
        m = ConcreteModel()
        m.x = Var(bounds=(-10, 10))
        m.y = Var(bounds=(0, 100))
        m.disjunction = Disjunction(
            expr=[[m.x + m.y <= 4, m.x - m.y <= 2], [m.x <= -5]]
        )
        m.obj = Objective(expr=m.x + m.y)
        discrete_util = self._initialize_discrete_problem(
            m,
            calc_disjunctive_bounds=True,
            obbt_disjunctive_bounds=True,
            mip_solver=mip_solver,
        )
        discrete = discrete_util.parent_block()

        lb, ub = discrete.disjunction.disjuncts[0]._disj_var_bounds[discrete.x]
        self.assertAlmostEqual(lb, -10)
        self.assertAlmostEqual(ub, 3)


@unittest.skipUnless(mcpp_available(), "MC++ interface is not available")
@unittest.skipUnless(
    SolverFactory(mip_solver).available() and SolverFactory(nlp_solver).available(),
    "Required subsolvers %s are not available" % ([mip_solver, nlp_solver],),
)
class TestGLOAWithDisjunctiveBounds(unittest.TestCase):
    """Solve a small nonconvex GDP through GLOA with disjunctive bound
    computation enabled, exercising the full affine-cut path.

    A local NLP solver is sound for these runs: with either disjunct
    fixed, the subproblem is convex (one convex feasible region plus a
    linear objective), so ipopt's local solves are globally optimal and
    GLOA's convergence guarantee holds. Keep the subproblems convex if
    this model is ever changed."""

    def make_model(self):
        m = ConcreteModel()
        m.x = Var(bounds=(-10, 10))
        m.y = Var(bounds=(-10, 10))
        m.disjunction = Disjunction(
            expr=[[m.y >= m.x**2 + 1], [m.y >= m.x**2 - 3 * m.x + 2]]
        )
        m.obj = Objective(expr=m.y)
        return m

    def test_gloa_with_fbbt_disjunctive_bounds(self):
        m = self.make_model()
        SolverFactory('gdpopt.gloa').solve(
            m,
            mip_solver=mip_solver,
            nlp_solver=nlp_solver,
            calc_disjunctive_bounds=True,
        )
        self.assertAlmostEqual(value(m.obj), -0.25, places=4)

    def test_gloa_with_obbt_disjunctive_bounds(self):
        m = self.make_model()
        SolverFactory('gdpopt.gloa').solve(
            m,
            mip_solver=mip_solver,
            nlp_solver=nlp_solver,
            calc_disjunctive_bounds=True,
            obbt_disjunctive_bounds=True,
        )
        self.assertAlmostEqual(value(m.obj), -0.25, places=4)


if __name__ == '__main__':
    unittest.main()
