# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import pyomo.common.unittest as unittest
from pyomo.contrib.gdpopt.ldsda import GDP_LDSDA_Solver, SearchPhase
from pyomo.environ import (
    Binary,
    Block,
    ConcreteModel,
    Constraint,
    Integers,
    Objective,
    Param,
    RangeSet,
    SetOf,
    SolverFactory,
    Var,
    inequality,
    log,
    maximize,
    minimize,
    value,
)
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import SolverResults


class _TracingZeroDOFSolver(GDP_LDSDA_Solver):
    """Lightweight subclass that records calls to _evaluate_zero_dof_subproblem."""

    def __init__(self):
        super().__init__()
        self.zero_dof_calls = []

    def _evaluate_zero_dof_subproblem(
        self, subproblem, external_var_value, search_type, config
    ):
        res = super()._evaluate_zero_dof_subproblem(
            subproblem, external_var_value, search_type, config
        )
        self.zero_dof_calls.append((external_var_value, res))
        return res


def _solve_forbidding_subproblem_solver(model, **solve_kwargs):
    """Run LDSDA with a registered guard solver that fails if solve() is called."""
    solver_name = '_test_ldsda_zero_dof_forbid_solver'

    class _ForbidSolver:
        def available(self, exception_flag=True):
            return True

        def solve(self, sub, **kwds):
            raise AssertionError(
                "Subproblem solver must not be invoked for 0-DOF fixed subproblems"
            )

    SolverFactory.register(solver_name)(_ForbidSolver)
    try:
        solver = _TracingZeroDOFSolver()
        solver.solve(model, minlp_solver=solver_name, **solve_kwargs)
        return solver
    finally:
        SolverFactory.unregister(solver_name)


class TestLDSDAZeroDOF(unittest.TestCase):
    """Mock-free tests for direct 0-DOF subproblem evaluation in GDPopt LDSDA."""

    def test_zero_dof_fixed_subproblem_evaluated_without_invoking_solver(self):
        """When preprocessing fixes all active variables, LDSDA evaluates
        feasibility and objective directly without calling the subproblem solver."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x == 5.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x == 2.0)
        m.d3 = Disjunct()
        m.d3.c1 = Constraint(expr=m.x == 1.0)
        m.d3.c2 = Constraint(expr=m.x >= 3.0)  # Infeasible 0-DOF disjunct
        m.disj = Disjunction(expr=[m.d1, m.d2, m.d3])
        m.obj = Objective(expr=m.x**2, sense=minimize)

        _solve_forbidding_subproblem_solver(
            m, disjunction_list=[m.disj], starting_point=[1]
        )

        self.assertAlmostEqual(value(m.obj), 4.0, places=5)
        self.assertAlmostEqual(value(m.x), 2.0, places=5)
        self.assertTrue(value(m.d2.indicator_var))

    @unittest.skipUnless(
        SolverFactory('ipopt').available(False), "ipopt solver not available"
    )
    def test_zero_dof_solves_cleanly_with_live_ipopt_without_nl_writer_crash(self):
        """With minlp_solver='ipopt', 0-DOF subproblems solve cleanly instead
        of crashing in the NL writer with 'No variables appear in the Pyomo model'."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x == 4.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x == 2.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=(m.x - 1.0) ** 2, sense=minimize)

        SolverFactory('gdpopt.ldsda').solve(
            m, minlp_solver='ipopt', disjunction_list=[m.disj], starting_point=[1]
        )

        self.assertAlmostEqual(value(m.obj), 1.0, places=5)
        self.assertAlmostEqual(value(m.x), 2.0, places=5)
        self.assertTrue(value(m.d2.indicator_var))

    def test_zero_dof_handles_division_by_zero_and_domain_errors_in_constraints_and_obj(
        self,
    ):
        """ZeroDivisionError or domain errors in 0-DOF constraints or objectives
        are treated as infeasible inside _evaluate_zero_dof_subproblem."""
        # 1. ZeroDivisionError inside a 0-DOF constraint that bypasses FBBT
        #    (1 / (x - 2) <= 5 at x == 2)
        m_con = ConcreteModel()
        m_con.x = Var(bounds=(0, 10))
        m_con.d1 = Disjunct()
        m_con.d1.c1 = Constraint(expr=m_con.x == 2.0)
        m_con.d2 = Disjunct()
        m_con.d2.c1 = Constraint(expr=m_con.x == 5.0)
        m_con.disj = Disjunction(expr=[m_con.d1, m_con.d2])
        m_con.c_div = Constraint(expr=1.0 / (m_con.x - 2.0) <= 5.0)
        m_con.obj = Objective(expr=m_con.x, sense=minimize)

        solver_con = _solve_forbidding_subproblem_solver(
            m_con, disjunction_list=[m_con.disj], starting_point=[1]
        )
        self.assertIn(((1,), (False, None)), solver_con.zero_dof_calls)
        self.assertAlmostEqual(value(m_con.obj), 5.0, places=5)
        self.assertTrue(value(m_con.d2.indicator_var))

        # 2. ZeroDivisionError in a 0-DOF objective
        m_obj = ConcreteModel()
        m_obj.x = Var(bounds=(0, 10))
        m_obj.d1 = Disjunct()
        m_obj.d1.c = Constraint(expr=m_obj.x == 0.0)
        m_obj.d2 = Disjunct()
        m_obj.d2.c = Constraint(expr=m_obj.x == 2.0)
        m_obj.disj = Disjunction(expr=[m_obj.d1, m_obj.d2])
        m_obj.obj = Objective(expr=1.0 / m_obj.x, sense=minimize)

        _solve_forbidding_subproblem_solver(
            m_obj, disjunction_list=[m_obj.disj], starting_point=[1]
        )
        self.assertAlmostEqual(value(m_obj.obj), 0.5, places=5)
        self.assertTrue(value(m_obj.d2.indicator_var))

        # 3. Domain error log(-1) in 0-DOF objective
        m_log = ConcreteModel()
        m_log.x = Var(bounds=(-5, 10))
        m_log.d1 = Disjunct()
        m_log.d1.c = Constraint(expr=m_log.x == -1.0)
        m_log.d2 = Disjunct()
        m_log.d2.c = Constraint(expr=m_log.x == 1.0)
        m_log.disj = Disjunction(expr=[m_log.d1, m_log.d2])
        m_log.obj = Objective(expr=log(m_log.x), sense=minimize)

        _solve_forbidding_subproblem_solver(
            m_log, disjunction_list=[m_log.disj], starting_point=[1]
        )
        self.assertAlmostEqual(value(m_log.obj), 0.0, places=5)
        self.assertTrue(value(m_log.d2.indicator_var))

    def test_zero_dof_respects_constraint_tolerance_bound_checks_and_maximize(self):
        """0-DOF constraint checking honors config.constraint_tolerance,
        rejects bound violations inside _evaluate_zero_dof_subproblem (not just
        via FBBT), and supports maximize sense."""
        # 1. 1e-8 violation is within default config.constraint_tolerance (1e-6)
        m_tol = ConcreteModel()
        m_tol.x = Var(bounds=(0, 10))
        m_tol.d1 = Disjunct()
        m_tol.d1.c1 = Constraint(expr=m_tol.x == 2.0)
        m_tol.d1.c2 = Constraint(expr=m_tol.x >= 2.0 + 1e-8)
        m_tol.d2 = Disjunct()
        m_tol.d2.c1 = Constraint(expr=m_tol.x == 5.0)
        m_tol.disj = Disjunction(expr=[m_tol.d1, m_tol.d2])
        m_tol.obj = Objective(expr=m_tol.x, sense=minimize)

        _solve_forbidding_subproblem_solver(
            m_tol, disjunction_list=[m_tol.disj], starting_point=[2]
        )
        self.assertAlmostEqual(value(m_tol.obj), 2.0, places=5)
        self.assertTrue(value(m_tol.d1.indicator_var))

        # 2. Global equality chain propagates x=10 to z with ub=9.99995,
        #    bypassing FBBT so _evaluate_zero_dof_subproblem rejects (1,)
        m_max = ConcreteModel()
        m_max.x = Var(bounds=(9.99992, 10.0))
        m_max.y = Var(bounds=(9.99992, 10.0))
        m_max.z = Var(bounds=(9.99991, 9.99995))
        m_max.c1 = Constraint(expr=m_max.x == m_max.y)
        m_max.c2 = Constraint(expr=m_max.y == m_max.z)
        m_max.d1 = Disjunct()
        m_max.d1.c = Constraint(expr=m_max.x == 10.0)
        m_max.d2 = Disjunct()
        m_max.d2.c = Constraint(expr=m_max.x == 9.99993)
        m_max.disj = Disjunction(expr=[m_max.d1, m_max.d2])
        m_max.obj = Objective(expr=m_max.x, sense=maximize)

        solver_max = _solve_forbidding_subproblem_solver(
            m_max, disjunction_list=[m_max.disj], starting_point=[1]
        )
        self.assertIn(((1,), (False, None)), solver_max.zero_dof_calls)
        self.assertAlmostEqual(value(m_max.obj), 9.99993, places=5)
        self.assertTrue(value(m_max.d2.indicator_var))

    def test_zero_dof_post_deactivation_infinite_param_bounds_and_inactive_block_vars(
        self,
    ):
        """Covers post-deactivate_trivial_constraints 0-DOF detection,
        parameterized -inf/+inf constraint bounds, and bound/domain checking on
        active variables declared inside deactivated Blocks."""
        # 1. Post-deactivation 0-DOF: z * y <= 5 with z fixed 0 leaves 0 DOF
        #    only after contrib.deactivate_trivial_constraints removes it
        m_post = ConcreteModel()
        m_post.x = Var(bounds=(0, 10))
        m_post.y = Var(bounds=(0, 10))
        m_post.z = Var(bounds=(0, 1))
        m_post.z.fix(0.0)
        m_post.d1 = Disjunct()
        m_post.d1.c = Constraint(expr=m_post.x == 5.0)
        m_post.d2 = Disjunct()
        m_post.d2.c = Constraint(expr=m_post.x == 2.0)
        m_post.disj = Disjunction(expr=[m_post.d1, m_post.d2])
        m_post.triv = Constraint(expr=m_post.z * m_post.y <= 5.0)
        m_post.obj = Objective(expr=m_post.x, sense=minimize)

        solver_post = _solve_forbidding_subproblem_solver(
            m_post, disjunction_list=[m_post.disj], starting_point=[1]
        )
        # First call returns None (y still in triv), second returns feasible!
        self.assertIn(((1,), None), solver_post.zero_dof_calls)
        self.assertIn(((2,), (True, 2.0)), solver_post.zero_dof_calls)
        self.assertAlmostEqual(value(m_post.obj), 2.0, places=5)

        # 2. Mutable Param bounds initialized to -inf / +inf are satisfied
        m_inf = ConcreteModel()
        m_inf.x = Var(bounds=(0, 10))
        m_inf.lb_p = Param(initialize=float('-inf'), mutable=True)
        m_inf.ub_p = Param(initialize=float('inf'), mutable=True)
        m_inf.d1 = Disjunct()
        m_inf.d1.c = Constraint(expr=m_inf.x == 4.0)
        m_inf.d2 = Disjunct()
        m_inf.d2.c = Constraint(expr=m_inf.x == 2.0)
        m_inf.disj = Disjunction(expr=[m_inf.d1, m_inf.d2])
        m_inf.c_inf = Constraint(expr=inequality(m_inf.lb_p, m_inf.x, m_inf.ub_p))
        m_inf.obj = Objective(expr=m_inf.x, sense=minimize)

        _solve_forbidding_subproblem_solver(
            m_inf, disjunction_list=[m_inf.disj], starting_point=[1]
        )
        self.assertAlmostEqual(value(m_inf.obj), 2.0, places=5)
        self.assertTrue(value(m_inf.d2.indicator_var))

        # 3. Active variable declared on a deactivated Block must still be
        #    validated against its variable bounds and discrete domain
        m_inact = ConcreteModel()
        m_inact.x = Var(bounds=(9.99992, 10.0))
        m_inact.b = Block()
        m_inact.b.y = Var(bounds=(9.99992, 10.0))
        m_inact.b.z = Var(bounds=(9.99991, 9.99995))
        m_inact.b.deactivate()
        m_inact.c1 = Constraint(expr=m_inact.x == m_inact.b.y)
        m_inact.c2 = Constraint(expr=m_inact.b.y == m_inact.b.z)
        m_inact.d1 = Disjunct()
        m_inact.d1.c = Constraint(expr=m_inact.x == 10.0)
        m_inact.d2 = Disjunct()
        m_inact.d2.c = Constraint(expr=m_inact.x == 9.99993)
        m_inact.disj = Disjunction(expr=[m_inact.d1, m_inact.d2])
        m_inact.obj = Objective(expr=m_inact.x, sense=maximize)

        _solve_forbidding_subproblem_solver(
            m_inact, disjunction_list=[m_inact.disj], starting_point=[1]
        )
        self.assertAlmostEqual(value(m_inact.obj), 9.99993, places=5)
        self.assertTrue(value(m_inact.d2.indicator_var))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_zero_constraint_tolerance_does_not_regress_non_zero_dof_gdp(self):
        """Passing constraint_tolerance=0.0 must not cause
        contrib.deactivate_trivial_constraints to reject satisfied equalities."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.y = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c1 = Constraint(expr=m.x == 3.0)
        m.d1.c2 = Constraint(expr=m.y >= 1.0)
        m.d2 = Disjunct()
        m.d2.c1 = Constraint(expr=m.x == 1.0)
        m.d2.c2 = Constraint(expr=m.y >= 1.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x + m.y, sense=minimize)

        SolverFactory('gdpopt.ldsda').solve(
            m,
            minlp_solver='glpk',
            disjunction_list=[m.disj],
            starting_point=[1],
            constraint_tolerance=0.0,
        )
        self.assertAlmostEqual(value(m.obj), 2.0, places=5)
        self.assertTrue(value(m.d2.indicator_var))

    def test_zero_dof_discrete_domains_zero_objectives_and_non_improving_return(self):
        """Covers Integers, large RangeSet, empty SetOf, float-noisy SetOf,
        Binary bool, 0 active objectives, and feasible non-improving return."""
        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        config.logger = None
        solver.pyomo_results = SolverResults()
        solver.pyomo_results.problem.sense = minimize
        solver.UB = 1.0

        # 1. Unfixed Integers with empty integer interval [0.2, 0.8] -> infeasible
        m_int = ConcreteModel()
        m_int.x = Var(bounds=(0, 10))
        m_int.x.fix(2.0)
        m_int.k = Var(domain=Integers, bounds=(0.2, 0.8))
        m_int.obj = Objective(expr=m_int.x, sense=minimize)
        self.assertEqual(
            solver._evaluate_zero_dof_subproblem(
                m_int, (1,), SearchPhase.NEIGHBOR, config
            ),
            (False, None),
        )

        # 2. Large unfixed RangeSet(0, 10000, 2) with bounds (0.5, 1.5) -> infeasible
        m_big = ConcreteModel()
        m_big.x = Var(bounds=(0, 10))
        m_big.x.fix(2.0)
        m_big.k = Var(domain=RangeSet(0, 10000, 2), bounds=(0.5, 1.5))
        m_big.obj = Objective(expr=m_big.x, sense=minimize)
        self.assertEqual(
            solver._evaluate_zero_dof_subproblem(
                m_big, (1,), SearchPhase.NEIGHBOR, config
            ),
            (False, None),
        )

        # 3. Empty discrete SetOf([]) -> infeasible
        m_empty = ConcreteModel()
        m_empty.x = Var(bounds=(0, 10))
        m_empty.x.fix(2.0)
        m_empty.k = Var(domain=SetOf([]))
        m_empty.obj = Objective(expr=m_empty.x, sense=minimize)
        self.assertEqual(
            solver._evaluate_zero_dof_subproblem(
                m_empty, (1,), SearchPhase.NEIGHBOR, config
            ),
            (False, None),
        )

        # 4. Fixed variable outside RangeSet(0, 10, 2) -> infeasible
        m_step = ConcreteModel()
        m_step.x = Var(bounds=(0, 10))
        m_step.x.fix(2.0)
        m_step.k = Var(domain=RangeSet(0, 10, 2))
        m_step.k.set_value(3.0, skip_validation=True)
        m_step.k.fix()
        m_step.obj = Objective(expr=m_step.x, sense=minimize)
        self.assertEqual(
            solver._evaluate_zero_dof_subproblem(
                m_step, (1,), SearchPhase.NEIGHBOR, config
            ),
            (False, None),
        )

        # 5. Non-integer SetOf([0.3, 0.7]) with 0.1 + 0.2 rounding noise + Binary bool
        #    -> feasible non-improving returns (False, obj_val)
        m_ok = ConcreteModel()
        m_ok.x = Var(domain=SetOf([0.3, 0.7]))
        m_ok.x.set_value(0.1 + 0.2, skip_validation=True)
        m_ok.x.fix()
        m_ok.b = Var(domain=Binary)
        m_ok.b.fix(True)
        m_ok.obj = Objective(expr=m_ok.x + 3.0, sense=minimize)
        res_ok = solver._evaluate_zero_dof_subproblem(
            m_ok, (1,), SearchPhase.NEIGHBOR, config
        )
        self.assertFalse(res_ok[0])
        self.assertAlmostEqual(res_ok[1], 3.3, places=10)

        # 6. Zero active objectives returns None (not falsely infeasible)
        m_no_obj = ConcreteModel()
        m_no_obj.x = Var(bounds=(0, 10))
        m_no_obj.x.fix(2.0)
        self.assertIsNone(
            solver._evaluate_zero_dof_subproblem(
                m_no_obj, (1,), SearchPhase.NEIGHBOR, config
            )
        )


if __name__ == '__main__':
    unittest.main()
