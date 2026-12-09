# ____________________________________________________________________________________
#
# Pyomo: Python Optimization Modeling Objects
# Copyright (c) 2008-2026 National Technology and Engineering Solutions of Sandia, LLC
# Under the terms of Contract DE-NA0003525 with National Technology and Engineering
# Solutions of Sandia, LLC, the U.S. Government retains certain rights in this
# software.  This software is distributed under the 3-clause BSD License.
# ____________________________________________________________________________________

import pyomo.common.unittest as unittest
from pyomo.common.errors import InfeasibleConstraintException
from pyomo.contrib.gdpopt.ldsda import GDP_LDSDA_Solver
from pyomo.environ import (
    Block,
    ConcreteModel,
    Constraint,
    Objective,
    SolverFactory,
    TransformationFactory,
    Var,
    minimize,
    value,
)
from pyomo.gdp import Disjunct, Disjunction
from pyomo.opt import TerminationCondition as tc


def _has_bigm_block(model):
    return any(
        blk.name.startswith('_pyomo_gdp_bigm_reformulation')
        for blk in model.component_data_objects(Block, active=None, descend_into=True)
    )


def _solve_and_capture_subproblems(model, base_solver_name, **solve_kwargs):
    """Run LDSDA with a lightweight registered wrapper solver that delegates to
    a real solver while recording whether each solved subproblem used BigM."""
    wrapper_name = '_test_ldsda_fix_disjuncts_wrapper'
    used_bigm = []
    real_opt = SolverFactory(base_solver_name)

    class _RecordingSolver:
        def available(self, exception_flag=True):
            return real_opt.available(exception_flag)

        def solve(self, sub, **kwds):
            used_bigm.append(_has_bigm_block(sub))
            return real_opt.solve(sub, **kwds)

    SolverFactory.register(wrapper_name)(_RecordingSolver)
    try:
        SolverFactory('gdpopt.ldsda').solve(
            model, minlp_solver=wrapper_name, **solve_kwargs
        )
    finally:
        SolverFactory.unregister(wrapper_name)
    return used_bigm


class TestLDSDAFixDisjuncts(unittest.TestCase):
    """Mock-free tests for reachable fixed-disjunct propagation and
    gdp.fix_disjuncts reduction in GDP_LDSDA_Solver."""

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_fixed_disjuncts_avoids_bigm_on_fully_fixed_gdp(self):
        """When all reachable disjuncts are fixed, LDSDA applies
        gdp.fix_disjuncts instead of creating a BigM reformulation block."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 5)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x, sense=minimize)

        used_bigm = _solve_and_capture_subproblems(
            m, 'glpk', disjunction_list=[m.disj], starting_point=[1]
        )

        self.assertTrue(len(used_bigm) >= 2)
        self.assertFalse(any(used_bigm))
        self.assertAlmostEqual(value(m.obj), 2.0, places=5)

    @unittest.skipUnless(
        SolverFactory('ipopt').available(False), "ipopt solver not available"
    )
    def test_fixed_disjuncts_solves_unbounded_nonlinear_gdp_with_ipopt(self):
        """gdp.fix_disjuncts handles nonlinear disjuncts without requiring
        finite BigM bounds on inactive disjunct variables and solves with ipopt."""
        m = ConcreteModel()
        # Unbounded variable x: gdp.bigm would fail (no finite M), whereas
        # gdp.fix_disjuncts drops the inactive disjunct cleanly.
        m.x = Var(initialize=1.0)
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=(m.x - 5.0) ** 2 <= 1.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=(m.x - 2.0) ** 2 <= 1.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x**2, sense=minimize)

        # Register a tiny wrapper around live ipopt so LDSDA receives
        # problem.upper_bound even on base where direct IPOPT leaves it unset.
        wrapper_name = '_test_ldsda_fix_disjuncts_ipopt'
        used_bigm = []
        ipopt = SolverFactory('ipopt')

        class _IpoptWrapper:
            def available(self, exception_flag=True):
                return ipopt.available(exception_flag)

            def solve(self, sub, **kwds):
                used_bigm.append(_has_bigm_block(sub))
                res = ipopt.solve(sub, **kwds)
                if res.solver.termination_condition in (tc.optimal, tc.locallyOptimal):
                    obj = next(sub.component_data_objects(Objective, active=True))
                    res.problem.upper_bound = value(obj)
                return res

        SolverFactory.register(wrapper_name)(_IpoptWrapper)
        try:
            SolverFactory('gdpopt.ldsda').solve(
                m,
                minlp_solver=wrapper_name,
                disjunction_list=[m.disj],
                starting_point=[1],
            )
        finally:
            SolverFactory.unregister(wrapper_name)

        self.assertTrue(len(used_bigm) >= 2)
        self.assertFalse(any(used_bigm))
        self.assertAlmostEqual(value(m.obj), 1.0, places=4)
        self.assertAlmostEqual(value(m.x), 1.0, places=4)
        self.assertTrue(value(m.d2.indicator_var))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_partially_fixed_disjuncts_fall_back_to_bigm(self):
        """When a secondary disjunction remains unfixed, _propagate_fixed_disjuncts
        returns False and LDSDA falls back cleanly to gdp.bigm."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.y = Var(bounds=(0, 10))
        m.dx1 = Disjunct()
        m.dx1.c = Constraint(expr=m.x >= 4)
        m.dx2 = Disjunct()
        m.dx2.c = Constraint(expr=m.x >= 1)
        m.disj_x = Disjunction(expr=[m.dx1, m.dx2])

        m.dy1 = Disjunct()
        m.dy1.c = Constraint(expr=m.y >= 3)
        m.dy2 = Disjunct()
        m.dy2.c = Constraint(expr=m.y >= 2)
        m.disj_y = Disjunction(expr=[m.dy1, m.dy2])
        m.obj = Objective(expr=m.x + m.y, sense=minimize)

        used_bigm = _solve_and_capture_subproblems(
            m, 'glpk', disjunction_list=[m.disj_x], starting_point=[1]
        )

        self.assertTrue(len(used_bigm) >= 2)
        self.assertTrue(all(used_bigm))
        self.assertAlmostEqual(value(m.obj), 3.0, places=5)

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_xor_complement_and_fbbt_propagation_fixes_implied_disjunction(self):
        """Linearized constraint FBBT + XOR complement propagation fixes
        implied secondary disjunctions so gdp.fix_disjuncts is applied."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.use = Disjunct([1, 2])
        m.skip = Disjunct([1, 2])
        m.use[1].c = Constraint(expr=m.x >= 6.0)
        m.use[2].c = Constraint(expr=m.x >= 3.0)
        m.d = Disjunction([1, 2], rule=lambda mod, k: [mod.use[k], mod.skip[k]])
        m.choose = Constraint(
            expr=m.use[1].binary_indicator_var + m.use[2].binary_indicator_var == 1
        )
        m.obj = Objective(expr=m.x, sense=minimize)

        used_bigm = _solve_and_capture_subproblems(
            m, 'glpk', disjunction_list=[m.d[1]], starting_point=[1]
        )

        self.assertTrue(len(used_bigm) >= 2)
        self.assertFalse(any(used_bigm))
        self.assertAlmostEqual(value(m.obj), 3.0, places=5)

    def test_near_binary_deactivated_disjunct_indicator_is_normalized_for_fix_disjuncts(
        self,
    ):
        """A deactivated disjunct whose binary indicator is fixed to a
        near-binary value within integer_tolerance (e.g. 1e-7) is snapped to
        exact 0 so gdp.fix_disjuncts does not raise GDP_Error."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 5.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.d1.deactivate()
        m.d1.binary_indicator_var.fix(1e-7)
        m.d2.indicator_var.fix(True)

        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()
        self.assertTrue(solver._propagate_fixed_disjuncts(m, config))
        self.assertEqual(value(m.d1.binary_indicator_var), 0)
        self.assertFalse(value(m.d1.indicator_var))

        # Must apply cleanly without raising GDP_Error
        TransformationFactory('gdp.fix_disjuncts').apply_to(m)
        self.assertFalse(m.disj.active)
        self.assertFalse(m.d1.active)
        self.assertTrue(m.d2.active)

    def test_propagate_fixed_disjuncts_rejects_inconsistent_indicators(self):
        """Conflicting indicator/binary values, non-binary fixed values, and
        deactivated disjuncts fixed True raise InfeasibleConstraintException."""
        solver = GDP_LDSDA_Solver()
        config = solver.CONFIG()

        # 1. Multiple disjuncts fixed True in an XOR disjunction
        m1 = ConcreteModel()
        m1.d1 = Disjunct()
        m1.d2 = Disjunct()
        m1.disj = Disjunction(expr=[m1.d1, m1.d2], xor=True)
        m1.d1.indicator_var.fix(True)
        m1.d2.indicator_var.fix(True)
        with self.assertRaises(InfeasibleConstraintException):
            solver._propagate_fixed_disjuncts(m1, config)

        # 2. Non-binary fixed binary_indicator_var=0.5
        m2 = ConcreteModel()
        m2.d1 = Disjunct()
        m2.d2 = Disjunct()
        m2.disj = Disjunction(expr=[m2.d1, m2.d2])
        m2.d1.binary_indicator_var.set_value(0.5, skip_validation=True)
        m2.d1.binary_indicator_var.fix()
        with self.assertRaises(InfeasibleConstraintException):
            solver._propagate_fixed_disjuncts(m2, config)

        # 3. Deactivated disjunct fixed True
        m3 = ConcreteModel()
        m3.d1 = Disjunct()
        m3.d2 = Disjunct()
        m3.disj = Disjunction(expr=[m3.d1, m3.d2])
        m3.d1.deactivate()
        m3.d1.indicator_var.fix(True)
        with self.assertRaises(InfeasibleConstraintException):
            solver._propagate_fixed_disjuncts(m3, config)

        # 4. Crossed bounds on unfixed binary indicator variable
        m4 = ConcreteModel()
        m4.d1 = Disjunct()
        m4.d2 = Disjunct()
        m4.disj = Disjunction(expr=[m4.d1, m4.d2])
        m4.d1.binary_indicator_var.setlb(0.8)
        m4.d1.binary_indicator_var.setub(0.2)
        with self.assertRaises(InfeasibleConstraintException):
            solver._propagate_fixed_disjuncts(m4, config)

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_nested_disjunction_inside_false_outer_disjunct_is_ignored(self):
        """Nested disjunctions inside a False-fixed outer disjunct must not
        be enforced as globally active."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.s1 = Disjunct()
        m.d1.s1.c = Constraint(expr=m.x >= 8.0)
        m.d1.s2 = Disjunct()
        m.d1.s2.c = Constraint(expr=m.x >= 6.0)
        m.d1.inner = Disjunction(expr=[m.d1.s1, m.d1.s2])
        m.link1 = Constraint(
            expr=m.d1.s1.binary_indicator_var <= m.d1.binary_indicator_var
        )
        m.link2 = Constraint(
            expr=m.d1.s2.binary_indicator_var <= m.d1.binary_indicator_var
        )
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.outer = Disjunction(expr=[m.d1, m.d2])
        m.obj = Objective(expr=m.x, sense=minimize)

        SolverFactory('gdpopt.ldsda').solve(
            m, minlp_solver='glpk', disjunction_list=[m.outer], starting_point=[2]
        )

        self.assertAlmostEqual(value(m.obj), 2.0, places=5)
        self.assertTrue(value(m.d2.indicator_var))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_non_xor_disjunction_all_false_is_infeasible_without_gdp_error(self):
        """A secondary non-XOR disjunction forced all-False is treated cleanly
        as infeasible rather than crashing gdp.fix_disjuncts with GDP_Error."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 5.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.outer = Disjunction(expr=[m.d1, m.d2])

        m.o1 = Disjunct()
        m.o1.c = Constraint(expr=m.x >= 1.0)
        m.o2 = Disjunct()
        m.o2.c = Constraint(expr=m.x >= 1.0)
        m.sec_or = Disjunction(expr=[m.o1, m.o2], xor=False)
        m.forbid_o1 = Constraint(
            expr=m.o1.binary_indicator_var <= 1 - m.d2.binary_indicator_var
        )
        m.forbid_o2 = Constraint(
            expr=m.o2.binary_indicator_var <= 1 - m.d2.binary_indicator_var
        )
        m.obj = Objective(expr=m.x, sense=minimize)

        SolverFactory('gdpopt.ldsda').solve(
            m, minlp_solver='glpk', disjunction_list=[m.outer], starting_point=[1]
        )

        self.assertAlmostEqual(value(m.obj), 5.0, places=5)
        self.assertTrue(value(m.d1.indicator_var))

    @unittest.skipUnless(
        SolverFactory('glpk').available(False), "glpk solver not available"
    )
    def test_deactivated_block_with_stale_disjunct_does_not_reject_subproblem(self):
        """A deactivated Block containing a deactivated Disjunct does not
        falsely trigger infeasibility in _propagate_fixed_disjuncts."""
        m = ConcreteModel()
        m.x = Var(bounds=(0, 10))
        m.d1 = Disjunct()
        m.d1.c = Constraint(expr=m.x >= 4.0)
        m.d2 = Disjunct()
        m.d2.c = Constraint(expr=m.x >= 2.0)
        m.disj = Disjunction(expr=[m.d1, m.d2])
        m.inactive_blk = Block()
        m.inactive_blk.stale = Disjunct()
        m.inactive_blk.stale.deactivate()
        m.inactive_blk.stale.indicator_var.fix(True)
        m.inactive_blk.deactivate()
        m.obj = Objective(expr=m.x, sense=minimize)

        SolverFactory('gdpopt.ldsda').solve(
            m, minlp_solver='glpk', disjunction_list=[m.disj], starting_point=[1]
        )
        self.assertAlmostEqual(value(m.obj), 2.0, places=5)


if __name__ == '__main__':
    unittest.main()
